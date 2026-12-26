"""Push limits only apply to the models they were fitted with.

The three files — two models, one limits table — reach a running service one
at a time and in no fixed order. These tests run the real tables through
every order and look at what a subscriber gets.
"""
from __future__ import annotations

import dataclasses
import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import structlog
from fastapi.testclient import TestClient

pytest.importorskip("pyarrow")

from dmi_nowcast_core import postprocess as pp
from dmi_nowcast_core.push_thresholds import (
    LoadedModels,
    limits_match,
    validate_thresholds,
)
from dmi_nowcast_core.radar_truth import truth_header
from dmi_nowcast_sidecar import quality_job
from dmi_nowcast_sidecar.app import create_app
from dmi_nowcast_sidecar.compute import CycleEngine
from dmi_nowcast_sidecar.config import Config
from dmi_nowcast_sidecar.push import service as service_mod
from dmi_nowcast_sidecar.push.postprocess import PostprocessTable, document_problem
from dmi_nowcast_sidecar.push.store import NewSubscription, PushStore
from dmi_nowcast_sidecar.push.service import PushService
from dmi_nowcast_sidecar.push.thresholds import ThresholdTable, loaded_models
from dmi_nowcast_sidecar.sync import THRESHOLDS_FILE, install_file
from tests import test_postprocess_hold as tph
from tests import test_postprocess_v2 as tv2
from tests import test_push_threshold_table as tpt

GAUGE_AT = "2026-09-24T09:28:00+00:00"
RADAR_WET_AT = "2026-12-28T10:00:00+00:00"
RADAR_ONSET_AT = "2026-12-28T11:00:00+00:00"


@pytest.fixture(scope="module")
def fitted() -> pp.PostprocessModel:
    return tv2._fitted()[0]


def _model(fitted, target: str, *, radar: bool) -> str:
    stamp = GAUGE_AT
    if radar:
        stamp = RADAR_WET_AT if target == pp.TARGET_WET else RADAR_ONSET_AT
    return dataclasses.replace(
        fitted, target=target, fitted_at_utc=stamp,
        truth=truth_header() if radar else None,
    ).dumps()


def _limits(*, radar: bool, percent: int) -> dict:
    row = tpt._lead_row(
        percent, onset_threshold_pct=percent, single_threshold_pct=percent,
    )
    doc = {**tpt._table_doc(), "leads": {"30": row}}
    if radar:
        doc["models"] = {
            "truth": "radar", "wet_fitted_at_utc": RADAR_WET_AT,
            "onset_fitted_at_utc": RADAR_ONSET_AT,
        }
    assert validate_thresholds(doc) == []
    return doc


class Files:
    """A data directory with the served files and an engine reading them."""

    def __init__(self, root: Path, fitted) -> None:
        self.root, self.fitted = root, fitted
        self.engine = SimpleNamespace(
            postprocess=PostprocessTable(root / "postprocess.json"),
            onset_postprocess=PostprocessTable(
                root / "postprocess_push.json", target=pp.TARGET_ONSET,
            ),
        )
        self.path = root / "push_thresholds.json"
        self.table = ThresholdTable(
            self.path, models=lambda: loaded_models(self.engine, "postprocess"),
        )

    def models(self, *, radar: bool, only: str | None = None) -> None:
        for name, target in (
            ("postprocess.json", pp.TARGET_WET),
            ("postprocess_push.json", pp.TARGET_ONSET),
        ):
            if only in (None, target):
                (self.root / name).write_text(
                    _model(self.fitted, target, radar=radar),
                )

    def limits(self, *, radar: bool, percent: int) -> None:
        body = json.dumps(_limits(radar=radar, percent=percent)).encode()
        status, error, _ = install_file(self.path, THRESHOLDS_FILE, body, None)
        assert (status, error) == ("updated", None)

    def cycle(self) -> tuple[bool, int]:
        """A cycle start and a fan-out: ``(mismatch, percent)``."""
        for table in (self.engine.postprocess, self.engine.onset_postprocess):
            table.note_changed()
            table.maybe_reload()
        self.table.maybe_reload()
        return self.table.limits_mismatch, self.table.effective(30)[0]


@pytest.fixture
def files(tmp_path: Path, fitted) -> Files:
    out = Files(tmp_path, fitted)
    out.models(radar=False)
    out.limits(radar=False, percent=35)
    assert out.cycle() == (False, 35)
    return out


class TestTheOrderOfArrival:
    def test_new_limits_before_new_models(self, files: Files) -> None:
        files.limits(radar=True, percent=47)
        with structlog.testing.capture_logs() as logs:
            assert files.cycle() == (False, 35)       # the .prev copy
        assert "push_thresholds_previous_in_use" in [e["event"] for e in logs]
        files.models(radar=True)
        assert files.cycle() == (False, 47)

    def test_new_models_before_new_limits(self, files: Files) -> None:
        files.models(radar=True)
        with structlog.testing.capture_logs() as logs:
            mismatch, _percent = files.cycle()
            files.cycle()
        assert mismatch
        assert files.table.onset_rule(30) is None and files.table.document is None
        # Once, not once per cycle.
        errors = [e for e in logs if e["event"] == "push_thresholds_mismatch"]
        assert len(errors) == 1 and errors[0]["log_level"] == "error"
        files.limits(radar=True, percent=47)
        assert files.cycle() == (False, 47)

    def test_one_new_model_matches_neither_table(self, files: Files) -> None:
        files.limits(radar=True, percent=47)
        for target in (pp.TARGET_WET, pp.TARGET_ONSET):
            files.models(radar=False)
            files.models(radar=True, only=target)
            assert files.cycle()[0]

    def test_the_way_back(self, files: Files) -> None:
        files.limits(radar=True, percent=47)
        files.models(radar=True)
        assert files.cycle() == (False, 47)
        files.models(radar=False)
        assert files.cycle() == (False, 35)

    def test_a_refit_of_one_model_unpairs_the_limits(self, files: Files) -> None:
        files.models(radar=True)
        files.limits(radar=True, percent=47)
        assert files.cycle() == (False, 47)
        doc = json.loads((files.root / "postprocess.json").read_text())
        doc["fitted_at_utc"] = "2027-01-04T10:00:00+00:00"
        (files.root / "postprocess.json").write_text(json.dumps(doc))
        assert files.cycle()[0]


class TestTheLegacyPairIsUnchanged:
    def test_gauge_models_and_a_table_without_the_block(self, files: Files) -> None:
        assert files.table.onset_rule(30) == (35, 35)

    def test_no_table_at_all_is_still_the_fallback(
        self, tmp_path: Path, fitted,
    ) -> None:
        files = Files(tmp_path, fitted)
        files.models(radar=False)
        assert files.cycle() == (False, 40)
        files.models(radar=True)
        assert files.cycle()[0]                 # radar models, no radar limits

    def test_no_model_at_all_takes_the_table_as_it_always_did(
        self, tmp_path: Path, fitted,
    ) -> None:
        files = Files(tmp_path, fitted)
        files.limits(radar=False, percent=35)
        assert files.cycle() == (False, 35)
        files.limits(radar=True, percent=47)
        assert files.cycle() == (False, 35)

    def test_before_the_first_cycle_nothing_is_said(
        self, tmp_path: Path, fitted,
    ) -> None:
        files = Files(tmp_path, fitted)
        files.limits(radar=True, percent=47)
        files.table.maybe_reload()
        assert not files.table.limits_mismatch

    def test_an_instance_on_the_curve_never_uses_model_limits(
        self, files: Files,
    ) -> None:
        files.models(radar=True)
        files.limits(radar=True, percent=47)
        files.cycle()
        table = ThresholdTable(
            files.path, models=lambda: loaded_models(files.engine, "curve"),
        )
        table.maybe_reload()
        assert table.effective(30)[0] == 35


def test_the_match_rule() -> None:
    radar = LoadedModels("radar", RADAR_WET_AT, "radar", RADAR_ONSET_AT)
    doc = _limits(radar=True, percent=47)
    assert limits_match(doc, radar)
    # The same instant written another way.
    other = {**doc, "models": {**doc["models"],
                               "wet_fitted_at_utc": "2026-12-28T10:00:00Z"}}
    assert limits_match(other, radar)
    for change in (
        {"wet_truth": "gauge"}, {"onset_truth": None},
        {"wet_fitted_at_utc": GAUGE_AT}, {"onset_fitted_at_utc": None},
    ):
        assert not limits_match(doc, dataclasses.replace(radar, **change))
    legacy = _limits(radar=False, percent=35)
    assert not limits_match(legacy, radar)
    assert limits_match(legacy, LoadedModels("gauge", GAUGE_AT, None, None))
    # Limits that use no onset model do not care which one is loaded.
    single = json.loads(json.dumps(doc))
    single["leads"]["30"].pop("onset_threshold_pct")
    single["leads"]["30"].pop("single_threshold_pct")
    single["models"]["onset_fitted_at_utc"] = None
    assert validate_thresholds(single) == []
    assert limits_match(single, dataclasses.replace(radar, onset_truth="gauge"))


@pytest.mark.parametrize("block", [
    "radar", {}, {"truth": "satellite", "wet_fitted_at_utc": RADAR_WET_AT},
    {"truth": "radar", "wet_fitted_at_utc": "yesterday",
     "onset_fitted_at_utc": RADAR_ONSET_AT},
    {"truth": "radar", "wet_fitted_at_utc": RADAR_WET_AT},
])
def test_a_malformed_block_is_refused(block) -> None:
    doc = {**_limits(radar=False, percent=35), "models": block}
    assert any(p.startswith("models") for p in validate_thresholds(doc))


# ---------------------------------------------------------------------------
# What the subscriber gets
# ---------------------------------------------------------------------------


@pytest.fixture
def push_config(minimal_config: Config) -> Config:
    from dmi_nowcast_sidecar.config import PushConfig

    minimal_config.push = PushConfig(
        enabled=True, vapid_subject=tpt.SUBJECT, lead_options=[30],
        probability_source="postprocess",
    )
    return minimal_config


def _service(config: Config, files: Files, monkeypatch) -> PushService:
    monkeypatch.setattr(
        service_mod, "sample_point",
        lambda products, geo, lat, lon, **kw: tpt._Sample(0.9, 30),
    )
    sent: list[dict] = []

    def _send(**kw):
        sent.append(kw)
        return SimpleNamespace(ok=True, gone=False, status=201, error=None)

    monkeypatch.setattr(service_mod.fanout, "send", _send)
    service = PushService(
        config, engine=files.engine, store=PushStore(files.root / "s.sqlite"),
        vapid_private_pem=b"pem", public_key="key", thresholds=files.table,
    )
    service.sent = sent  # type: ignore[attr-defined]
    return service


def _subscribe(service: PushService, endpoint: str, percent: int | None) -> None:
    service.store.upsert(NewSubscription(
        endpoint=endpoint, p256dh=tpt.P256DH, auth=tpt.AUTH,
        lat=tpt.HOME_LAT, lon=tpt.HOME_LON, threshold_pct=percent, lead_min=30,
        quiet_enabled=False, quiet_start="22:00", quiet_end="07:00",
        tz="UTC", lang="da",
    ))


def test_a_mismatch_silences_the_table_and_not_an_own_percent(
    push_config: Config, files: Files, monkeypatch,
) -> None:
    service = _service(push_config, files, monkeypatch)
    _subscribe(service, tpt.ENDPOINT_A, None)
    _subscribe(service, tpt.ENDPOINT_B, 60)
    files.models(radar=True)
    files.cycle()
    ts = tpt.RADAR_TS
    summary = service._evaluate_and_send(None, None, ts, ts)
    assert summary["limits_mismatch"] is True
    assert summary["skipped_no_limits"] == 1
    assert summary["notified"] == 1 and len(service.sent) == 1
    assert service.store.get(tpt.ENDPOINT_B).armed is False
    waiting = service.store.get(tpt.ENDPOINT_A)
    assert waiting.armed and waiting.last_eval_radar_ts is None

    files.limits(radar=True, percent=47)
    files.cycle()
    ts += timedelta(minutes=10)
    summary = service._evaluate_and_send(None, None, ts, ts)
    assert summary["limits_mismatch"] is False
    assert summary["notified"] == 1
    assert service.store.get(tpt.ENDPOINT_A).armed is False


def test_a_warning_already_sent_is_not_retracted_by_a_mismatch(
    push_config: Config, files: Files, monkeypatch,
) -> None:
    service = _service(push_config, files, monkeypatch)
    _subscribe(service, tpt.ENDPOINT_A, None)
    ts = tpt.RADAR_TS
    assert service._evaluate_and_send(None, None, ts, ts)["notified"] == 1
    monkeypatch.setattr(
        service_mod, "sample_point",
        lambda products, geo, lat, lon, **kw: tpt._Sample(0.0, 30),
    )
    files.models(radar=True)
    files.cycle()
    for _ in range(4):
        ts += timedelta(minutes=10)
        assert service._evaluate_and_send(None, None, ts, ts)["all_clear"] == 0
    assert len(service.sent) == 1


async def test_station_rows_keep_coming_and_warn_nobody(
    push_config: Config, files: Files, tmp_path: Path,
) -> None:
    from tests import test_station_eval as tse
    from dmi_nowcast_sidecar.station_eval import StationEvalService

    points = tmp_path / "points.json"
    points.write_text(json.dumps(tse.POINTS))
    push_config.station_eval.enabled = True
    push_config.station_eval.points_file = points
    files.models(radar=True)
    files.cycle()
    service = StationEvalService(
        push_config, tse._engine(tse._products(0.99), observed=0.0),
        thresholds=files.table,
    )
    await service.after_cycle(tse._cycle_result())
    rows = tse._read_partition(push_config)
    assert len(rows) == 2
    assert {r["action"] for r in rows} == {"none"}
    assert {r["threshold_pct"] for r in rows} == {None}
    assert service.last_summary["limits_mismatch"] is True


def test_health_says_so(push_config: Config, fitted) -> None:
    engine = CycleEngine(push_config)
    app = create_app(push_config, engine=engine, auto_start_scheduler=False)
    root = Path(push_config.storage.data_dir)
    with TestClient(app) as client:
        assert client.get("/healthz").json()["limits_mismatch"] is False
        for name, target in (
            ("postprocess.json", pp.TARGET_WET),
            ("postprocess_push.json", pp.TARGET_ONSET),
        ):
            (root / name).write_text(_model(fitted, target, radar=True))
        (root / "push_thresholds.json").write_text(
            json.dumps(_limits(radar=False, percent=35)),
        )
        engine.postprocess.maybe_reload()
        engine.onset_postprocess.maybe_reload()
        app.state.push_thresholds.maybe_reload()
        assert client.get("/healthz").json()["limits_mismatch"] is True
        (root / "push_thresholds.json").write_text(
            json.dumps(_limits(radar=True, percent=47)),
        )
        options = client.get("/api/push/options").json()
        assert options["thresholds"]["30"]["onset_threshold_pct"] == 47
        assert client.get("/healthz").json()["limits_mismatch"] is False


# ---------------------------------------------------------------------------
# The nightly jobs keep their hands off
# ---------------------------------------------------------------------------


def _never(*_args, **_kw):
    pytest.fail("the nightly job must not run")


def _fit_block(root: Path, **options) -> dict:
    return {
        "enabled": True, "thresholds_out": str(root / "push_thresholds.json"),
        "options": {"decisions_dirs": [str(root)], "corpus_dir": str(root),
                    **options},
    }


class TestTheNightlyGuards:
    def test_radar_limits_are_not_refitted(self, tmp_path: Path) -> None:
        # On the single rule, so the guard for the onset rule cannot help.
        doc = _limits(radar=True, percent=47)
        doc["leads"]["30"] = tpt._lead_row(47)
        path = tmp_path / "push_thresholds.json"
        path.write_text(json.dumps(doc))
        lines: list[str] = []
        summary = quality_job.run_threshold_fit(
            _fit_block(tmp_path), fitter=_never, log=lines.append,
        )
        assert "radar" in summary["thresholds_skipped"]
        assert json.loads(path.read_text()) == doc
        assert lines[0].startswith("threshold_refit_skipped_radar_truth:")
        # A flaw that makes the service refuse the file changes nothing.
        path.write_text(json.dumps({**doc, "window": {}}))
        assert "thresholds_skipped" in quality_job.run_threshold_fit(
            _fit_block(tmp_path), fitter=_never,
        )

    def test_no_gauge_limits_for_a_radar_model(
        self, tmp_path: Path, fitted,
    ) -> None:
        doc = tpt._table_doc({"30": 45})
        path = tpt._write_table(tmp_path / "push_thresholds.json", doc)
        model = tmp_path / "postprocess.json"
        model.write_text(_model(fitted, pp.TARGET_WET, radar=True))
        summary = quality_job.run_threshold_fit(
            _fit_block(tmp_path, postprocess_model=str(model)), fitter=_never,
        )
        assert "radar" in summary["thresholds_skipped"]
        assert json.loads(path.read_text()) == doc

    def test_a_radar_model_the_job_could_otherwise_have_made(
        self, tmp_path: Path, fitted,
    ) -> None:
        out = tmp_path / "postprocess.json"
        # Logistic, v1, at-gauge: the nightly configuration to the letter.
        text = _model(fitted, pp.TARGET_WET, radar=True)
        out.write_text(text)
        summary = quality_job.run_postprocess_fit(tph._job(out), fitter=_never)
        assert "truth=radar" in summary["postprocess_skipped"]
        assert out.read_text() == text
        assert not (tmp_path / "postprocess.prev.json").exists()

    @pytest.mark.parametrize("left", [None, "{half a mod"])
    def test_no_gauge_model_beside_radar_limits(
        self, tmp_path: Path, left: str | None,
    ) -> None:
        """The model file is gone or broken: the limits still say radar."""
        out = tmp_path / "postprocess.json"
        if left is not None:
            out.write_text(left)
        (tmp_path / "push_thresholds.json").write_text(
            json.dumps(_limits(radar=True, percent=47)),
        )
        summary = quality_job.run_job(
            {
                "quality": {"out_json": str(tmp_path / "quality.json"),
                            "markdown_dir": None, "inputs": {}},
                "fit_postprocess": {"enabled": True, **tph._job(out)},
                "fit": _fit_block(tmp_path),
            },
            builder=lambda inputs, **kw: {"built_at_utc": "2026-12-29"},
            renderer=lambda report: "# quality\n",
            postprocess_fitter=_never, fitter=_never,
        )
        assert "radar" in summary["postprocess_skipped"]
        assert "radar" in summary["thresholds_skipped"]
        assert (out.read_text() if left else None) == left

    def test_a_gauge_model_is_refitted_as_before(
        self, tmp_path: Path, fitted,
    ) -> None:
        out = tmp_path / "postprocess.json"
        out.write_text(_model(fitted, pp.TARGET_WET, radar=False))
        summary = quality_job.run_postprocess_fit(
            tph._job(out), limits_path=tmp_path / "push_thresholds.json",
            fitter=lambda options: {"model": fitted, "summary": {}},
        )
        assert summary["postprocess_path"] == str(out)


# ---------------------------------------------------------------------------
# A model whose design is not the one it was fitted on
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def no_gauges() -> pp.PostprocessModel:
    rows, truth = tv2._rows()
    return pp.fit_postprocess(
        rows, truth, tv2.LEADS, design_leads=tv2.DESIGN_LEADS,
        settings=pp.FitSettings(
            design=pp.DESIGN_V2, drop_families=("gauge", "neighbour"),
        ),
    )


def _broken(model: pp.PostprocessModel) -> str:
    """The document the old code wrote: the full design, the narrow model."""
    doc = json.loads(model.dumps())
    doc["design"] = pp.design_spec(
        tv2._rows()[0], tv2.DESIGN_LEADS, version=pp.DESIGN_V2,
    ).to_json()
    return json.dumps(doc)


class TestTheLoadCheck:
    def test_a_model_without_gauges_is_served(
        self, tmp_path: Path, no_gauges,
    ) -> None:
        rows, _truth = tv2._rows()
        for model in (no_gauges, tv2._as_trees(no_gauges)):
            path = tmp_path / "postprocess.json"
            path.write_text(model.dumps())
            table = PostprocessTable(path)
            assert table.load() is not None and table.active
            want = model.predict(rows)
            got = table.predict_table(rows)
            assert sorted(got) == sorted(want)
            for lead in want:
                assert (got[lead] == want[lead]).all()

    def test_the_broken_file_is_refused_at_load_and_the_old_one_kept(
        self, tmp_path: Path, no_gauges,
    ) -> None:
        path = tmp_path / "postprocess.json"
        path.write_text(no_gauges.dumps())
        table = PostprocessTable(path)
        good = table.load()
        path.write_text(_broken(no_gauges))
        with structlog.testing.capture_logs() as logs:
            assert table.maybe_reload()
        assert table.model is good
        invalid = [e for e in logs if e["event"] == "push_postprocess_model_invalid"]
        assert "was fitted on" in invalid[0]["reason"]

    def test_a_model_with_inputs_from_a_newer_version_is_refused(
        self, tmp_path: Path, no_gauges,
    ) -> None:
        # Renamed everywhere, so the document agrees with itself: only the
        # name tells that nothing here fills the column.
        name = no_gauges.spec.extra_columns[0]
        text = no_gauges.dumps().replace(name, "rain_from_the_future")
        path = tmp_path / "postprocess.json"
        status, error, _ = install_file(
            path, "calibration/postprocess.json", text.encode(), None,
        )
        assert status == "failed"
        assert "does not produce: ['rain_from_the_future']" in error
        assert not path.exists()

    def test_sync_refuses_it(self, tmp_path: Path, no_gauges) -> None:
        path = tmp_path / "postprocess.json"
        status, error, _ = install_file(
            path, "calibration/postprocess.json", _broken(no_gauges).encode(), None,
        )
        assert status == "failed" and "was fitted on" in error
        assert not path.exists()

    def test_the_installer_refuses_it(self, tmp_path: Path, no_gauges) -> None:
        path = tmp_path / "postprocess.json"
        args = ("--stack", "private", "--dry-run", str(path))
        path.write_text(_broken(no_gauges))
        proc = tph._installer(tmp_path, *args)
        assert proc.returncode != 0
        assert "the service would refuse it" in proc.stderr
        path.write_text(no_gauges.dumps())
        proc = tph._installer(tmp_path, *args)
        assert proc.returncode == 0, proc.stderr
        assert "truth=gauge" in proc.stdout

    def test_an_unknown_truth_is_refused(self, fitted) -> None:
        doc = json.loads(fitted.dumps())
        doc["truth"] = {"kind": "satellite"}
        assert "satellite" in document_problem(json.dumps(doc), pp.TARGET_WET)


def test_the_installer_shows_which_models_the_limits_belong_to(
    tmp_path: Path,
) -> None:
    path = tmp_path / "push_thresholds.json"
    args = ("--stack", "private", "--dry-run", str(path))
    path.write_text(json.dumps(_limits(radar=True, percent=47)))
    proc = tph._installer(tmp_path, *args)
    assert proc.returncode == 0, proc.stderr
    assert f"belongs to: truth=radar wet={RADAR_WET_AT}" in proc.stdout
    path.write_text(json.dumps(
        {**_limits(radar=True, percent=47), "models": {"truth": "radar"}},
    ))
    proc = tph._installer(tmp_path, *args)
    assert proc.returncode != 0 and "models." in proc.stderr
