"""The quality report when the radar is the only truth.

Hand-built places with a radar reading every ten minutes, and warnings whose
grade can be worked out on paper. The definition itself (what is wet, what is
a start) is ``test_radar_truth.py``'s; what is held here is that the report
uses it everywhere, that a gauge can no longer decide anything, and that a
document never mixes the two truths. That a gauge report did not change is
``test_quality_report.py``, which runs unmodified.
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from dmi_nowcast_core.quality_report import (
    N_BINS,
    QualityInputs,
    build_quality_report,
    render_markdown,
    report_truth,
    validate_report,
)
from dmi_nowcast_core.station_store import obs_schema
from dmi_nowcast_core.warning_score import decision_table

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

UTC = timezone.utc
DAY = datetime(2026, 12, 3, tzinfo=UTC)
NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
A, B = "06180", "06181"
FRAMES = 72  # 00:00 to 11:50
#: Frame numbers with rain on the radar: A starts at 03:00 and 08:00.
WET = {A: {18, 19, 20, 48, 49}, B: set()}


def at(frame: int, minutes: float = 0.0) -> datetime:
    return DAY + timedelta(minutes=10 * frame + minutes)


def rows(*, wet=WET, missing=frozenset(), forecast=None) -> list[dict]:
    """One row per place and frame, decided 14 minutes after its image."""
    out = []
    for frame in range(FRAMES):
        for station in (A, B):
            if (station, frame) in missing:
                continue
            raining = frame in wet[station]
            out.append({
                "radar_ts": at(frame),
                "generated_at": at(frame, 14),
                "station_id": station,
                "p_rain": 0.1,
                "eta_min": None,
                "observed_mm_h": 2.0 if raining else 0.0,
                "forecast_now_mm_h": (
                    forecast(station, frame) if forecast
                    else (2.0 if raining else 0.0)
                ),
                "action": "none",
            })
    return out


def write_rows(root: Path, table_rows: list[dict]) -> Path:
    path = root / "replay" / "decisions" / "2026-12-03.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(decision_table(table_rows), path)
    return root / "replay"


def write_gauge(root: Path, wet: dict[str, set[int]]) -> Path:
    corpus = root / "corpus"
    schema = obs_schema()
    slots = [
        {
            "station_id": station, "observed_utc": at(frame),
            "parameter_id": "precip_past10min",
            "value": 0.4 if frame in wet[station] else 0.0,
        }
        for station in wet for frame in range(-24, FRAMES + 24)
    ]
    path = corpus / "stations" / "obs" / "2026" / "12.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(
        {
            name: pa.array([s.get(name) for s in slots], schema.field(name).type)
            for name in schema.names
        }, schema=schema,
    ), path)
    (corpus / "stations" / "station_points.json").write_text(json.dumps({
        "points": [
            {"id": A, "lat": 55.5, "lon": 12.1, "strata": {"station_kind": "Synop"}},
            {"id": B, "lat": 56.2, "lon": 10.2, "strata": {"station_kind": "Pluvio"}},
        ],
    }))
    return corpus


def warn(*sent: tuple[str, datetime, float]):
    """A decider that sends exactly these warnings."""
    def decide(_rows):
        out: dict[str, list] = {}
        for station, when, eta in sent:
            out.setdefault(station, []).append((when, eta, 0.6, None))
        return out
    return decide


def curve(lead: int = 30) -> dict:
    bins = [
        {
            "lo": k / 10, "hi": (k + 1) / 10, "n": 400, "eff_n": 400.0,
            "forecast_mean": k / 10 + 0.05, "observed_freq": k / 10 + 0.02,
        } for k in range(N_BINS)
    ]
    return {
        "lead_min": lead, "brier": 0.04, "brier_raw": 0.06, "n": 4000,
        "eff_n": 4000.0, "bins": bins,
    }


RELIABILITY = {
    "curves": [curve(10), curve(30)],
    "window": {
        "from": "2026-12-03T00:14:00Z", "to": "2026-12-03T12:04:00Z",
        "events": 72, "rows": 144, "points": 2, "starts": 2,
    },
    "frame_age": None, "threshold_mm_h": None, "mode": "postprocess_oof",
    "fold": "month", "cv_folds": 3,
    "per_point_brier": {30: {A: 0.05, B: 0.03}},
}

#: Two right (03:00 and 08:00), two wrong, one at the last frames.
SENT = (
    (A, at(15, 4), 25.0),    # 02:34, rain at 03:00: right
    (A, at(44, 4), 20.0),    # 07:24, rain at 08:00, 36 min: right on the extra ten
    (A, at(60, 4), 20.0),    # 10:04, nothing: wrong
    (B, at(30, 4), 20.0),    # 05:04, nothing: wrong
    (B, at(69, 4), 20.0),    # 11:34, its window ends after the last image
)


@pytest.fixture
def inputs(tmp_path: Path) -> QualityInputs:
    # The gauges disagree on purpose: they saw the 03:00 rain, nothing at
    # 08:00, and rain of their own at B that the radar never showed.
    return QualityInputs(
        truth="radar",
        replay_dir=write_rows(tmp_path, rows()),
        corpus_dir=write_gauge(tmp_path, {A: {18, 19, 20}, B: {33, 34}}),
        now=NOW,
        decide_warnings=warn(*SENT),
        min_station_warnings=1,
    )


@pytest.fixture
def report(inputs: QualityInputs) -> dict:
    return build_quality_report(inputs, radar_reliability=RELIABILITY)


class TestWarnings:
    def test_the_radar_grades_them(self, report: dict) -> None:
        got = report["headline"]["warnings"]
        assert (got["warnings"], got["hits"], got["false_alarms"]) == (4, 2, 2)
        assert (got["misses"], got["pod"], got["far"]) == (0, 1.0, 0.5)
        # Waiting for its images, not wrong.
        assert got["pending"] == 1
        # eta - (start - sent): 25 - 26 and 20 - 36.
        assert got["lead_error_min"]["p50"] == pytest.approx(-8.5)

    @pytest.mark.parametrize("minutes, right", [(40, True), (41, False), (0, False)])
    def test_the_window_is_half_open_at_the_send(
        self, inputs: QualityInputs, minutes: int, right: bool,
    ) -> None:
        """Right in ``(sent, sent + 30 + 10]``: 40 minutes yes, 41 and 0 no."""
        sent = at(18) - timedelta(minutes=minutes)
        report = build_quality_report(replace(
            inputs, decide_warnings=warn((A, sent, 20.0), (B, at(30), 20.0)),
        ))
        stations = {
            f["properties"]["station_id"]: f["properties"]
            for f in report["stations"]["features"]
        }
        assert stations[A]["warn_far"] == (0.0 if right else 1.0)

    def test_two_warnings_may_both_be_right_about_one_start(
        self, inputs: QualityInputs,
    ) -> None:
        """Neither is wrong, and the one start is caught once, not twice."""
        report = build_quality_report(replace(inputs, decide_warnings=warn(
            (A, at(14, 4), 20.0), (A, at(16, 4), 20.0),
        )))
        got = report["headline"]["warnings"]
        assert (got["hits"], got["false_alarms"], got["misses"]) == (2, 0, 1)
        assert got["pod"] == 0.5

    def test_a_missing_image_is_unknown_never_dry(
        self, inputs: QualityInputs, tmp_path: Path,
    ) -> None:
        holes = write_rows(tmp_path / "holes", rows(missing={(B, 32)}))
        report = build_quality_report(replace(inputs, replay_dir=holes))
        got = report["headline"]["warnings"]
        assert got["unscorable"] == 1
        assert (got["warnings"], got["false_alarms"]) == (3, 1)

    def test_rain_after_a_hole_is_not_a_start(
        self, inputs: QualityInputs, tmp_path: Path,
    ) -> None:
        holes = write_rows(tmp_path / "holes", rows(missing={(A, 45)}))
        got = build_quality_report(
            replace(inputs, replay_dir=holes),
        )["headline"]["warnings"]
        assert (got["hits"], got["misses"]) == (1, 0)


class TestGaugeCheck:
    def test_it_counts_the_same_warnings_the_gauge_confirmed(
        self, report: dict,
    ) -> None:
        # Confirmed: A at 02:34, and B at 05:04, which the radar called
        # wrong. Not: A at 07:24, right by the radar. The pending one is out.
        assert report["gauge_check"] == {
            "warnings": 4, "confirmed": 2, "share": 0.5,
        }

    def test_no_gauges_is_not_measured_and_nothing_else_changes(
        self, inputs: QualityInputs, report: dict,
    ) -> None:
        alone = build_quality_report(
            replace(inputs, corpus_dir=None), radar_reliability=RELIABILITY,
        )
        assert alone["gauge_check"] is None
        assert alone["headline"]["warnings"] == report["headline"]["warnings"]
        assert alone["raining_now"] == report["raining_now"]


class TestRainingNow:
    def test_it_is_the_image_of_that_moment_never_the_rows_own(
        self, inputs: QualityInputs, tmp_path: Path,
    ) -> None:
        """Decided 14 min after its image, a row meets the image after it."""
        perfect = write_rows(tmp_path / "p", rows(
            forecast=lambda s, k: 2.0 if k + 1 in WET[s] else 0.0,
        ))
        got = build_quality_report(replace(inputs, replay_dir=perfect))["raining_now"]
        assert (got["agreement"], got["pod"], got["far"]) == (1.0, 1.0, 0.0)
        # The old image on its own is wrong at each start and each end.
        assert got["observation_agreement"] < 1.0
        # The newest row's moment has no image yet.
        assert got["n_slots"] == 2 * (FRAMES - 1)

    def test_a_row_decided_on_a_fresh_image_is_left_out(
        self, inputs: QualityInputs, tmp_path: Path,
    ) -> None:
        fresh = [
            {**r, "generated_at": r["radar_ts"] + timedelta(minutes=2)}
            for r in rows()
        ]
        got = build_quality_report(replace(
            inputs, replay_dir=write_rows(tmp_path / "f", fresh),
        ))
        assert got["raining_now"] is None


class TestDocument:
    def test_it_is_a_valid_radar_document(self, report: dict) -> None:
        assert report["truth"] == "radar"
        assert validate_report(report) == []
        assert json.loads(json.dumps(report)) == report

    def test_the_curve_is_the_served_model_and_there_is_no_gauge_curve(
        self, report: dict,
    ) -> None:
        assert report["reliability"] == {
            "radar": RELIABILITY["curves"], "gauge": None,
        }
        assert report["headline"]["reliability"]["gauge"] is None
        assert report["headline"]["reliability"]["radar"]["lead_min"] == 30
        assert report["windows"]["gauge"] is None
        assert report["windows"]["radar"]["events"] == 2

    def test_the_national_curve_never_stands_in_for_it(
        self, inputs: QualityInputs, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """No block means not measured, with the old corpus right there."""
        from dmi_nowcast_core import quality_report as module

        monkeypatch.setattr(
            module, "reliability_from_corpus",
            lambda *a, **k: pytest.fail("a corpus was read"),
        )
        some_file = next(Path(inputs.replay_dir).rglob("*.parquet"))
        report = build_quality_report(replace(
            inputs, radar_corpus=some_file, station_corpus=some_file,
        ))
        assert report["reliability"] == {"radar": None, "gauge": None}
        assert validate_report(report) == []

    def test_the_map_and_the_events_name_the_radar(self, report: dict) -> None:
        props = {
            f["properties"]["station_id"]: f["properties"]
            for f in report["stations"]["features"]
        }
        assert props[A]["brier_radar"] == 0.05
        assert props[A]["brier_gauge"] is None
        events = report["events"]
        assert [e["outcome"] for e in events].count("hit") == 2
        assert all(e["gauge_onset_utc"] is None for e in events)
        assert events[-1]["radar_onset_utc"] == "2026-12-03T03:00:00Z"

    def test_methods_carry_the_definition_as_numbers(self, report: dict) -> None:
        methods = report["methods"]
        assert methods["radar_rule"] == {
            "wet_mm_h": 0.5, "radius_km": 1.0, "dry_min": 60,
            "tolerance_min": 10, "frame_min": 10,
        }
        assert methods["frame_age_range_min"] == [14.0, 14.0]
        assert "radar-trained" in methods["reliability_probability"]
        assert "gauge-trained" not in json.dumps(methods)

    def test_the_markdown_reads_as_a_radar_report(self, report: dict) -> None:
        text = render_markdown(report)
        assert "confirmed 2 of 4 of these warnings" in text
        assert "Gauge truth" not in text
        assert "gauge pick" not in text

    def test_the_checker_refuses_a_mixed_document(self, report: dict) -> None:
        mixed = {**report, "reliability": {"radar": None, "gauge": [curve()]}}
        assert any("reliability.gauge" in p for p in validate_report(mixed))
        assert validate_report({**report, "truth": "both"})
        without = {k: v for k, v in report.items() if k != "gauge_check"}
        assert any("gauge_check" in p for p in validate_report(without))


class TestRefresh:
    def test_a_refresh_carries_the_curve_and_the_map_colours(
        self, inputs: QualityInputs, report: dict,
    ) -> None:
        live = build_quality_report(inputs, live_only=True, previous=report)
        assert live["reliability"] == report["reliability"]
        assert live["stations"] == report["stations"]
        assert live["gauge_check"] == report["gauge_check"]
        assert validate_report(live) == []

    def test_a_change_of_truth_needs_a_full_build(
        self, inputs: QualityInputs, report: dict,
    ) -> None:
        old = build_quality_report(replace(inputs, truth="gauge"))
        assert report_truth(old) == "gauge"
        for previous in (old, {k: v for k, v in old.items() if k != "truth"}):
            with pytest.raises(ValueError, match="rebuild it in full"):
                build_quality_report(inputs, live_only=True, previous=previous)
        with pytest.raises(ValueError, match="rebuild it in full"):
            build_quality_report(
                replace(inputs, truth="gauge"), live_only=True, previous=report,
            )


class TestLimits:
    @staticmethod
    def _limits(path: Path, models: dict | None) -> Path:
        row = {
            "threshold_pct": 35, "onset_threshold_pct": 47,
            "single_threshold_pct": 50, "insufficient": False, "f1": 0.5,
            "precision": 0.64, "recall": 0.44, "far": 0.36, "csi": 0.35,
            "warnings": 900, "hits": 576, "false_alarms": 324, "misses": 733,
            "late": 0, "plateau": None, "radar_plateau": [40, 50],
            "agrees_with_radar": False,
        }
        doc = {
            "schema_version": 1, "fitted_at_utc": "2026-12-28T12:00:00+00:00",
            "objective": {
                "metric": "f1", "min_useful_lead_min": 0.0, "plateau_frac": 0.95,
                "min_warnings": 30, "rearm_after_min": 60, "persistence_obs": 1,
                "tolerance_min": 10, "dry_min": 60,
            },
            "window": {
                "from": "2026-01-01T00:00:00+00:00",
                "to": "2026-12-01T00:00:00+00:00",
                "days": 300, "stations": 100, "rows": 1000,
            },
            "fallback_threshold_pct": 40, "leads": {"30": row},
        }
        if models is not None:
            doc["models"] = models
        path.write_text(json.dumps(doc))
        return path

    MODELS = {
        "truth": "radar", "wet_fitted_at_utc": "2026-12-28T10:00:00+00:00",
        "onset_fitted_at_utc": "2026-12-28T11:00:00+00:00",
    }

    def test_radar_limits_are_shown_and_cannot_disagree_with_the_radar(
        self, inputs: QualityInputs, tmp_path: Path,
    ) -> None:
        path = self._limits(tmp_path / "limits.json", self.MODELS)
        report = build_quality_report(replace(inputs, thresholds_path=path))
        row = report["thresholds"]["leads"]["30"]
        assert (row["threshold_pct"], row["precision"]) == (47, 0.64)
        assert row["agrees_with_radar"] is None
        assert row["radar_plateau"] is None
        assert validate_report(report) == []

    def test_limits_of_the_other_truth_are_not(
        self, inputs: QualityInputs, tmp_path: Path,
    ) -> None:
        old = self._limits(tmp_path / "old.json", None)
        new = self._limits(tmp_path / "new.json", self.MODELS)
        assert build_quality_report(
            replace(inputs, thresholds_path=old))["thresholds"] is None
        assert build_quality_report(replace(
            inputs, truth="gauge", thresholds_path=new))["thresholds"] is None


def test_a_gauge_document_says_so_and_carries_nothing_new(
    inputs: QualityInputs,
) -> None:
    report = build_quality_report(replace(inputs, truth="gauge"))
    assert report["truth"] == "gauge"
    assert "gauge_check" not in report
    assert "radar_onset_utc" not in json.dumps(report)
    assert "brier_radar" not in json.dumps(report)
    # 02:34 and 05:04 are the gauges' own two hits.
    assert report["headline"]["warnings"]["hits"] == 2
