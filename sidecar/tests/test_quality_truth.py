"""The quality build follows the served models: radar, or the rain gauges.

Three things are held here. A stored probability counts only when the served
model wrote it, and a row that does not say is trusted under the gauges only,
as it always was. The reliability curve is scored on rain on the radar when
the served model was fitted on it. And the job takes the truth and the limits
from the files the service serves from, and would rather keep the old report
than mix two truths in one.
"""
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
np = pytest.importorskip("numpy")

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from dmi_nowcast_core import postprocess as pp  # noqa: E402
from dmi_nowcast_core.push_thresholds import LoadedModels  # noqa: E402
from dmi_nowcast_core.radar_truth import truth_header  # noqa: E402
from dmi_nowcast_sidecar.gauge_reliability import (  # noqa: E402
    GaugeReliabilityOptions,
    gauge_reliability_from_decisions,
)
from dmi_nowcast_sidecar.quality_job import run_job  # noqa: E402
from dmi_nowcast_sidecar.served_models import (  # noqa: E402
    MODEL_WET_COLUMN,
    ServedModelsError,
    limits_path,
    read_served_models,
    served_truth,
)
from dmi_nowcast_sidecar.served_rule import ServedRuleDecider  # noqa: E402

from tests.test_served_rule import (  # noqa: E402
    DAY,
    DESIGN_LEADS,
    FRAMES,
    LEAD,
    LEADS,
    POST,
    STATION_A,
    STATIONS,
    _options,
    _rows,
    _stored,
    _thresholds_doc,
    model,  # noqa: F401 — the fixture
)

ONSET_AT = "2026-12-28T11:00:00+00:00"
#: What another model left in the rows: far over any limit, so a reader that
#: trusted it would warn at once.
STALE = 0.99


def _model_file(path: Path, model, *, truth=None, fitted_at=None) -> Path:  # noqa: F811
    doc = json.loads(model.dumps())
    if truth is not None:
        doc["truth"] = truth
    if fitted_at is not None:
        doc["fitted_at_utc"] = fitted_at
    path.write_text(json.dumps(doc))
    return path


def _store(tree: Path, model_id, value: float = STALE) -> None:
    """Write ``p_post_30`` into the tree, signed by ``model_id``.

    ``model_id`` ``"absent"`` leaves the column out, as an old file does;
    ``None`` is the column with nulls in it.
    """
    for path in tree.glob("*.parquet"):
        table = pq.read_table(path)
        n = table.num_rows
        if MODEL_WET_COLUMN in table.schema.names:
            table = table.drop_columns([MODEL_WET_COLUMN])
        table = table.append_column(POST, pa.array([value] * n, pa.float32()))
        if model_id != "absent":
            table = table.append_column(
                MODEL_WET_COLUMN, pa.array([model_id] * n, pa.string()),
            )
        pq.write_table(table, path)


class TestStoredProbabilities:
    """Which stored values the scoreboard and the curve may use."""

    @pytest.mark.parametrize("truth, signed, stands", [
        ("gauge", "absent", True),
        ("gauge", None, True),
        ("gauge", "current", True),
        ("gauge", "2026-01-01T00:00:00+00:00", False),
        ("radar", "absent", False),
        ("radar", None, False),
        ("radar", "current", True),
        ("radar", "2026-01-01T00:00:00+00:00", False),
    ])
    def test_only_the_served_models_own(
        self, tmp_path: Path, model, truth, signed, stands,  # noqa: F811
    ) -> None:
        options = _options(tmp_path, model, truth=truth)
        tree = Path(options.decisions_dirs[0])
        _store(tree, model.fitted_at_utc if signed == "current" else signed)
        rows = _stored(tree)

        decider = ServedRuleDecider(options)
        got = decider(rows)
        stats = decider.stats
        assert stats["error"] is None
        if stands:
            assert stats["rows_post_stored"] == len(rows)
            assert stats["rows_post_computed"] == 0
            assert got[STATION_A][0][2] == pytest.approx(STALE)
        else:
            # A has the features and is worked out again; B has none and
            # takes the engine's own fallback.
            assert stats["rows_post_stored"] == 0
            assert stats["rows_post_computed"] == FRAMES
            assert stats["rows_post_unfillable"] == FRAMES
            assert got[STATION_A][0][2] != pytest.approx(STALE)

    @pytest.mark.parametrize("signed, stands", [
        ("absent", False), (None, False), ("current", True),
    ])
    def test_the_curve_follows_the_same_rule(
        self, tmp_path: Path, model, signed, stands,  # noqa: F811
    ) -> None:
        options = _options(tmp_path, model)
        tree = Path(options.decisions_dirs[0])
        _store(tree, model.fitted_at_utc if signed == "current" else signed)
        block = gauge_reliability_from_decisions(GaugeReliabilityOptions(
            decisions_dirs=[tree], corpus_dir=tmp_path, leads=(LEAD,),
            probability_column=pp.POST_COLUMN_TEMPLATE,
            postprocess_model=options.postprocess_model,
            design_leads=DESIGN_LEADS, truth="radar",
        ))
        curve = {c["lead_min"]: c for c in block["curves"]}[LEAD]
        said = {
            round(b["forecast_mean"], 2) for b in curve["bins"] if b["n"]
        }
        assert (said == {STALE}) is stands


class TestRadarReliability:
    @staticmethod
    def _wet(index: int) -> bool:
        return index in (6, 7, 18, 19, 20)

    def _block(self, tmp_path: Path, model, *, missing=(), leads=(LEAD,)):  # noqa: F811
        rows = [
            {
                **row,
                "observed_mm_h": 1.5 if self._wet(self._index(row)) else 0.0,
            }
            for row in _rows() if self._index(row) not in missing
        ]
        options = _options(tmp_path, model, rows=rows)
        return gauge_reliability_from_decisions(GaugeReliabilityOptions(
            decisions_dirs=options.decisions_dirs,
            corpus_dir=tmp_path / "no-gauges-here", leads=leads,
            probability_column=pp.POST_COLUMN_TEMPLATE,
            postprocess_model=options.postprocess_model,
            design_leads=DESIGN_LEADS, truth="radar",
        ))

    @staticmethod
    def _index(row: dict) -> int:
        return int((row["radar_ts"] - DAY) / timedelta(minutes=10))

    def _by_hand(self, missing=()) -> list[bool]:
        """The outcome of every answerable row at A, by looking at the clock."""
        out = []
        for index in range(FRAMES):
            if index in missing:
                continue
            sent = 10 * index + 14
            window = [k for k in range(200) if sent < 10 * k <= sent + LEAD]
            known = [k for k in window if k < FRAMES and k not in missing]
            wet = any(self._wet(k) for k in known)
            if wet or known == window:
                out.append(wet)
        return out

    @pytest.mark.parametrize("missing", [(), (12,)])
    def test_rain_on_the_radar_is_the_outcome(
        self, tmp_path: Path, model, missing,  # noqa: F811
    ) -> None:
        block = self._block(tmp_path, model, missing=missing)
        curve = {c["lead_min"]: c for c in block["curves"]}[LEAD]
        expected = self._by_hand(missing)
        # Only A carries features, so only A has a probability to grade.
        assert curve["n"] == len(expected)
        rained = sum(
            b["n"] * b["observed_freq"] for b in curve["bins"] if b["n"]
        )
        assert rained == pytest.approx(sum(expected))
        assert set(block["per_point_brier"][LEAD]) == {STATION_A}

    def test_a_place_without_a_probability_still_feeds_the_radar_record(
        self, tmp_path: Path, model,  # noqa: F811
    ) -> None:
        """B is never graded, but its starts are part of what the radar saw."""
        block = self._block(tmp_path, model)
        assert block["window"]["starts"] == 2 * len(STATIONS)
        assert block["window"]["rows"] == FRAMES * len(STATIONS)

    def test_the_models_own_horizons_are_added(self, tmp_path: Path, model) -> None:  # noqa: F811
        block = self._block(tmp_path, model)
        assert [c["lead_min"] for c in block["curves"]] == list(LEADS)


class TestServedModels:
    def test_the_truth_is_the_files_own(self, tmp_path: Path, model) -> None:  # noqa: F811
        old = _model_file(tmp_path / "old.json", model)
        new = _model_file(tmp_path / "new.json", model, truth=truth_header())
        assert served_truth(read_served_models()) == "gauge"
        assert served_truth(read_served_models(old)) == "gauge"
        assert served_truth(read_served_models(old, old)) == "gauge"
        assert served_truth(read_served_models(new, tmp_path / "none.json")) == "radar"
        with pytest.raises(ServedModelsError, match="disagree"):
            served_truth(read_served_models(new, old))

    def test_the_limits_are_the_ones_that_belong_to_the_models(
        self, tmp_path: Path,
    ) -> None:
        gauge = LoadedModels("gauge", "2026-09-26T00:00:00+00:00")
        radar = LoadedModels(
            "radar", "2026-12-28T10:00:00+00:00", "radar", ONSET_AT,
        )
        path = tmp_path / "push_thresholds.json"
        prev = tmp_path / "push_thresholds.prev.json"
        # No file at all: the fallback the gauge models always had, but
        # nothing to grade the radar models by.
        assert limits_path(path, gauge) == path
        with pytest.raises(ServedModelsError):
            limits_path(path, radar)
        _thresholds_doc(path)
        assert limits_path(path, gauge) == path
        with pytest.raises(ServedModelsError):
            limits_path(path, radar)
        # The new limits arrive, the old ones move aside.
        _radar_limits(path)
        with pytest.raises(ServedModelsError):
            limits_path(path, gauge)
        assert limits_path(path, radar) == path
        _thresholds_doc(prev)
        assert limits_path(path, gauge) == prev


def _radar_limits(path: Path, wet_at: str = "2026-12-28T10:00:00+00:00") -> Path:
    _thresholds_doc(path)
    doc = json.loads(path.read_text())
    doc["models"] = {
        "truth": "radar", "wet_fitted_at_utc": wet_at,
        "onset_fitted_at_utc": None,
    }
    path.write_text(json.dumps(doc))
    return path


class TestJob:
    """``run_job`` with the real builder, on files the way a swap leaves them."""

    @pytest.fixture
    def config(self, tmp_path: Path, model) -> dict:  # noqa: F811
        rows = [
            {**r, "observed_mm_h": 1.5 if TestRadarReliability._wet(
                TestRadarReliability._index(r)) else 0.0}
            for r in _rows()
        ]
        options = _options(tmp_path, model, rows=rows)
        shared = {
            "decisions_dirs": [str(d) for d in options.decisions_dirs],
            "postprocess_model": str(options.postprocess_model),
            "design_leads": list(DESIGN_LEADS),
        }
        return {
            "quality": {
                "out_json": str(tmp_path / "quality.json"),
                "markdown_dir": None,
                "inputs": {
                    "replay_dir": str(tmp_path / "replay"),
                    "thresholds_path": str(options.thresholds_path),
                    "corpus_dir": str(tmp_path / "corpus"),
                    "now": "2026-09-04T12:00:00+00:00",
                },
            },
            "served_rule": {"enabled": True, "options": {
                **shared, "thresholds_path": str(options.thresholds_path),
                "lead_min": LEAD, "probability_source": "postprocess",
            }},
            "gauge_reliability": {"enabled": True, "options": {
                **shared, "corpus_dir": str(tmp_path / "corpus"),
                "leads": [LEAD],
                "probability_column": pp.POST_COLUMN_TEMPLATE,
            }},
        }

    @staticmethod
    def _swap_in_radar(config: dict, model) -> None:  # noqa: F811
        served = config["served_rule"]["options"]
        _model_file(
            Path(served["postprocess_model"]), model,
            truth=truth_header(), fitted_at="2026-12-28T10:00:00+00:00",
        )

    @staticmethod
    def _document(config: dict) -> dict:
        return json.loads(Path(config["quality"]["out_json"]).read_text())

    def test_a_swap_from_gauge_to_radar(
        self, config: dict, model, tmp_path: Path,  # noqa: F811
    ) -> None:
        assert run_job(config)["truth"] == "gauge"
        before = self._document(config)
        assert before["truth"] == "gauge"

        # The model is in, its limits are not: no rule to grade, and the
        # old report stays up.
        self._swap_in_radar(config, model)
        for live_only in (True, False):
            with pytest.raises(ServedModelsError):
                run_job(config, live_only=live_only)
        assert self._document(config) == before

        # Both in: the hourly refresh still will not mix the two truths.
        _radar_limits(tmp_path / "push_thresholds.json")
        with pytest.raises(ValueError, match="rebuild it in full"):
            run_job(config, live_only=True)
        assert self._document(config) == before

        summary = run_job(config)
        after = self._document(config)
        assert summary["schema_problems"] == []
        assert (summary["truth"], after["truth"]) == ("radar", "radar")
        assert after["reliability"]["gauge"] is None
        assert [c["lead_min"] for c in after["reliability"]["radar"]] == list(LEADS)
        assert after["methods"]["subscriber_rule"]["rows_post_stored"] == 0.0
        # And from here the refresh runs again.
        assert run_job(config, live_only=True)["mode"] == "live"
        assert self._document(config)["reliability"] == after["reliability"]

    def test_the_previous_limits_serve_until_the_model_arrives(
        self, config: dict, tmp_path: Path,
    ) -> None:
        """The new limits came first: the old pair goes on, page included."""
        limits = tmp_path / "push_thresholds.json"
        limits.rename(tmp_path / "push_thresholds.prev.json")
        _radar_limits(limits)
        summary = run_job(config)
        assert summary["truth"] == "gauge"
        assert summary["served_rule"]["threshold_source"] == "table"
        assert self._document(config)["thresholds"] is not None

    def test_a_broken_model_file_does_not_turn_a_radar_page_into_a_gauge_page(
        self, config: dict, model, tmp_path: Path,  # noqa: F811
    ) -> None:
        self._swap_in_radar(config, model)
        _radar_limits(tmp_path / "push_thresholds.json")
        run_job(config)
        before = self._document(config)
        Path(config["served_rule"]["options"]["postprocess_model"]).write_text("{")
        with pytest.raises(ServedModelsError, match="unreadable"):
            run_job(config)
        assert self._document(config) == before
