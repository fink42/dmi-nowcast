"""The combined-rule study (``scripts/combined_rule_study.py``): rule columns,
the engine equivalence of the indicator column, the picker and LOMO."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import combined_rule_study as study  # noqa: E402
import eta_revision_study as ers  # noqa: E402

NAN = float("nan")


def test_rule_columns():
    po = np.array([0.10, 0.26, 0.26, NAN, 0.50])
    pp = np.array([0.70, 0.20, 0.60, 0.90, NAN])
    col = study.rule_column
    np.testing.assert_array_equal(col(po, pp, "served", 0, 60), [1, 0, 1, 1, NAN])
    np.testing.assert_array_equal(col(po, pp, "onset", 26, 0), [0, 1, 1, NAN, 1])
    # Combined rules skip a row with either input missing.
    np.testing.assert_array_equal(col(po, pp, "or", 26, 60), [1, 1, 1, NAN, NAN])
    np.testing.assert_array_equal(col(po, pp, "and", 26, 60), [0, 0, 1, NAN, NAN])
    # 0.5 * 0.26 + 0.5 * 0.60 = 0.43
    np.testing.assert_array_equal(col(po, pp, "blend", 0.5, 43), [0, 0, 1, NAN, NAN])


def test_threshold_edge_is_the_engines_comparison():
    # p == pct / 100 fires (>=), exactly as push.engine.evaluate compares.
    p = np.array([0.35, 0.34999999])
    np.testing.assert_array_equal(study.rule_column(p, p, "served", 0, 35), [1, 0])


def test_indicator_column_replays_like_the_probability():
    """The engine only reads ``over``: p at thr and the indicator at 50 %
    produce the same pushes, including skips of null rows and re-arm."""
    rng = np.random.default_rng(1)
    n = 200
    radar = np.arange(n, dtype=np.int64) * 10 * ers.US_PER_MIN
    radar[120:] += 60 * ers.US_PER_MIN  # a coverage gap
    p = rng.uniform(0, 1, n)
    p[rng.uniform(size=n) < 0.1] = NAN
    arrays = {"radar": radar, "gen": radar + 5 * ers.US_PER_MIN, "p30": p,
              "eta": np.where(rng.uniform(size=n) < 0.5, 15.0, NAN),
              "intensity": np.full(n, NAN), "observed": np.where(rng.uniform(size=n) < 0.1, 2.0, 0.0),
              "forecast": np.full(n, NAN)}
    direct = ers.replay_pushes(arrays, 30, 45)
    ind = study.rule_column(p, p, "served", 0, 45)
    via = ers.replay_pushes({**arrays, "p30": ind}, 30, 50)
    assert direct == via
    assert len(direct[0]) > 0


def _counts(h, late, fa, miss):
    return np.array([h, late, fa, 0, miss])


def test_pick_cell_prefers_beating_served_on_both():
    served = _counts(20, 0, 80, 60)  # P 0.20, R 0.25
    train = {
        ("x", "hiF1_lowR"): _counts(30, 0, 20, 91),   # P .60 R .248: fails recall
        ("x", "both"): _counts(22, 0, 70, 58),        # P .239 R .275: beats both
        ("x", "both_lower_f1"): _counts(21, 0, 79, 59),
    }
    assert study.pick_cell(train, served) == (("x", "both"), True)
    # No cell beats served on both: plain max F1.
    train.pop(("x", "both"))
    train.pop(("x", "both_lower_f1"))
    train[("x", "worse")] = _counts(10, 0, 90, 70)
    assert study.pick_cell(train, served) == (("x", "hiF1_lowR"), False)


def test_lomo_scores_the_held_out_month_with_the_training_pick():
    # Four days: months 0, 0, 1, 1. Cell A is good in month 0, B in month 1.
    day_month = np.array([0, 0, 1, 1])
    served = np.array([_counts(5, 0, 5, 5)] * 4)
    a = np.array([_counts(9, 0, 1, 1)] * 2 + [_counts(1, 0, 9, 9)] * 2)
    b = np.array([_counts(1, 0, 9, 9)] * 2 + [_counts(9, 0, 1, 1)] * 2)
    daily = {(30, "served", 0, 45): served, (30, "or", 1, 0): a, (30, "or", 2, 0): b}
    res = study.lomo(daily, (30, "served", 0, 45), [(30, "or", 1, 0), (30, "or", 2, 0)], day_month)
    # Held-out month 0 is picked on month 1 (B wins there) and scored with B.
    assert res["picks"][0]["cell"] == ["or", 2, 0]
    assert res["picks"][1]["cell"] == ["or", 1, 0]
    np.testing.assert_array_equal(res["daily"], np.array([_counts(1, 0, 9, 9)] * 4))


def test_bootstrap_identical_rules_give_zero_delta():
    d = np.array([_counts(3, 1, 4, 2), _counts(1, 0, 2, 5), _counts(0, 0, 1, 1)])
    ci = study.bootstrap_delta(d, d, n=50)
    assert ci["d_precision_ci"] == [0.0, 0.0]
    assert ci["d_recall_ci"] == [0.0, 0.0]


class _InlinePool:
    """``ProcessPoolExecutor``'s shape, in this process.

    The study forks, and a fork after other tests have started threads
    (LightGBM, OpenCV, Arrow) can crash the child on macOS.
    """

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, tasks, chunksize=1):
        return map(fn, tasks)


def test_the_study_records_the_silent_gauge_rule(
    tmp_path, small_silent_rule, monkeypatch,
):
    """End to end over two stations, one of them silent. The sanity gate is
    pinned to the archive the study was written on, so it is not run here;
    the setting and the masked station-months are recorded."""
    monkeypatch.setattr(study, "ProcessPoolExecutor", _InlinePool)
    import json
    from datetime import datetime, timedelta, timezone

    import pyarrow as pa
    import pyarrow.parquet as pq

    from dmi_nowcast_core.metobs import Observation
    from dmi_nowcast_core.station_store import StationObsStore

    day = datetime(2026, 6, 1, tzinfo=timezone.utc)
    frames = [day + timedelta(minutes=10 * k) for k in range(36, 60)]
    rows = [(t, s) for t in frames for s in ("06180", "06120")]
    n = len(rows)
    table = pa.table({
        "radar_ts": pa.array([t for t, _s in rows], pa.timestamp("us", tz="UTC")),
        "generated_at": pa.array([t for t, _s in rows], pa.timestamp("us", tz="UTC")),
        "station_id": [s for _t, s in rows],
        **{c: pa.array([v] * n, pa.float64()) for c, v in (
            ("eta_min", 15.0), ("intensity_mm_h", 1.0),
            ("observed_mm_h", 0.0), ("forecast_now_mm_h", 0.0))},
        **{f"{kind}_{lead}": pa.array([0.9] * n, pa.float64())
           for kind in ("p_post", "p_onset") for lead in (20, 30, 45, 60)},
    })
    (tmp_path / "run").mkdir()
    pq.write_table(table, tmp_path / "run" / "a.parquet")
    StationObsStore(tmp_path / "corpus").append([
        Observation(station_id=s, observed_utc=day + timedelta(minutes=10 * k),
                    parameter_id="precip_past10min",
                    value=0.5 if s == "06180" and k in (50, 51) else 0.0)
        for s in ("06180", "06120") for k in range(1, 100)
    ])

    def run(name, *extra):
        assert study.main([
            "--post-dir", str(tmp_path / "run"), "--onset-dir", str(tmp_path / "run"),
            "--corpus-dir", str(tmp_path / "corpus"), "--out-dir", str(tmp_path / name),
            "--workers", "1", "--gate-only", *extra]) == 0
        return (json.loads((tmp_path / name / "results.json").read_text()),
                (tmp_path / name / "report.md").read_text())

    off, off_md = run("off")
    assert "silent_gauge_share" not in off["settings"] and "silent_gauge_months" not in off
    assert "Silent station-months" not in off_md
    assert off["sanity_gate"]["applies"] is False and off["sanity_gate"]["rows"] == []
    assert "not run" in off_md and "FAILED" not in off_md
    on, on_md = run("on", "--silent-gauge-share", "0.2")
    assert on["settings"]["silent_gauge_share"] == 0.2
    assert [(r["station_id"], r["month"]) for r in on["silent_gauge_months"]] == [("06120", "2026-06")]
    assert "06120 2026-06 (0.00 % wet" in on_md
    # The silent station has no known slot left, so it is not scored at all.
    assert (off["stations_scored"], on["stations_scored"]) == (2, 1)


# ---------------------------------------------------------------------------
# Other rules, other leads, the radar as the truth, a thresholds file
# ---------------------------------------------------------------------------


def test_todays_rule_and_the_grids_are_arguments():
    assert study.parse_served("20=35,30=22/35,60=30/0") == {
        20: (0, 35), 30: (22, 35), 60: (30, 0)}
    for bad in ("20=0", "20=0/0", "20=22/100", "20="):
        with pytest.raises(ValueError):
            study.parse_served(bad)
    assert study.parse_grid("10:40:2") == study.A_GRID
    assert study.parse_grid("35:85:5") == study.B_GRID
    assert study.parse_grid("47,50") == (47, 50)
    # The defaults are the study's own cells, unchanged.
    default = study.build_cells(study.LEADS)
    assert default == study.build_cells(
        study.LEADS, served={lead: (0, pct) for lead, pct in study.SERVED_PCT.items()})
    assert (30, "served", 0, 45) in default
    assert (15, "served", 22, 35) in study.build_cells([15], served={15: (22, 35)})
    # An AND rule as today's rule is the AND rule.
    po, pp = np.array([0.3, 0.3, 0.1]), np.array([0.4, 0.3, 0.9])
    np.testing.assert_array_equal(study.rule_column(po, pp, "served", 22, 35), [1, 0, 0])


def test_same_warnings_takes_the_most_hits_within_todays_number():
    served = _counts(20, 0, 80, 60)
    train = {
        ("and", "more"): _counts(60, 0, 60, 20),     # 120 warnings: too many
        ("and", "best"): _counts(45, 0, 55, 35),     # 100
        ("and", "fewer"): _counts(40, 0, 10, 40),
    }
    assert study.pick_same_warnings(train, served) == (("and", "best"), True)
    assert study.pick_same_warnings(
        {("and", "more"): train[("and", "more")]}, served)[0] == ("and", "more")
    assert study.pick_same_warnings({}, served) == (None, False)


def _model_file(path: Path, target: str, truth: dict | None, stamp: str) -> Path:
    import json

    path.write_text(json.dumps({
        "target": target, "fitted_at_utc": stamp,
        **({} if truth is None else {"truth": truth})}))
    return path


@pytest.fixture
def radar_rows(tmp_path: Path) -> Path:
    """Two places over two months. Rain starts at 12:00 every day; the new
    models see it 30 minutes ahead, and once a day something that is not
    there. Today's models only see the false one."""
    from datetime import datetime, timedelta, timezone

    import pyarrow as pa
    import pyarrow.parquet as pq

    days = [datetime(2026, m, d, tzinfo=timezone.utc) for m in (10, 11) for d in range(1, 6)]
    rows, new, old = [], [], []
    for day in days:
        for s in ("06180", "06120"):
            for k in range(36, 108):                 # 06:00 to 17:50
                rows.append((day + timedelta(minutes=10 * k), s, 2.0 if 72 <= k < 78 else 0.0))
                real, false = 69 <= k < 78, 96 <= k < 98
                new.append(0.8 if real else 0.4 if false else 0.05)
                old.append(0.8 if false else 0.05)
    base = {
        "radar_ts": pa.array([r[0] for r in rows], pa.timestamp("us", tz="UTC")),
        "generated_at": pa.array([r[0] for r in rows], pa.timestamp("us", tz="UTC")),
        "station_id": [r[1] for r in rows],
        "observed_mm_h": pa.array([r[2] for r in rows], pa.float64()),
        **{c: pa.array([v] * len(rows), pa.float64()) for c, v in (
            ("eta_min", 25.0), ("intensity_mm_h", 1.0), ("forecast_now_mm_h", 0.0))},
    }
    for name, p in (("new", new), ("old", old)):
        (tmp_path / name).mkdir()
        pq.write_table(pa.table({
            **base,
            **{f"{kind}_{lead}": pa.array(p, pa.float64())
               for kind in ("p_post", "p_onset") for lead in (15, 30)},
        }), tmp_path / name / "a.parquet")
    return tmp_path


def test_a_radar_study_writes_limits_for_its_two_models(radar_rows: Path, monkeypatch):
    import json

    from dmi_nowcast_core.push_thresholds import (
        LoadedModels, limits_match, load_thresholds, onset_rule)
    from dmi_nowcast_core.radar_truth import truth_header

    monkeypatch.setattr(study, "ProcessPoolExecutor", _InlinePool)
    root = radar_rows
    wet = _model_file(root / "w.json", "wet", truth_header(), "2026-12-28T10:00:00+00:00")
    onset = _model_file(root / "o.json", "onset", truth_header(), "2026-12-28T11:00:00+00:00")
    limits = root / "push_thresholds.json"
    args = [
        "--post-dir", str(root / "new"), "--onset-dir", str(root / "new"),
        "--served-post-dir", str(root / "old"), "--served-onset-dir", str(root / "old"),
        "--out-dir", str(root / "out"), "--truth", "radar", "--leads", "15,30",
        "--served", "15=22/35,30=45", "--a-grid", "20,50", "--b-grid", "20,50",
        "--pick", "same-warnings", "--workers", "1", "--out-thresholds", str(limits)]
    assert study.main(args) == 2                     # which models?
    assert not limits.exists()
    assert study.main([*args, "--wet-model", str(wet), "--onset-model", str(wet)]) == 2
    assert study.main([*args, "--wet-model", str(wet), "--onset-model", str(onset)]) == 0

    result = json.loads((root / "out" / "results.json").read_text())
    assert result["sanity_gate"]["applies"] is False
    lead = result["leads"]["30"]
    # Today's rule sends one warning a day and place, and none is right.
    assert (lead["served_in_sample"]["warnings"], lead["served_in_sample"]["hits"]) == (20, 0)
    best = lead["limits"]["and"]
    assert (best["warnings"], best["hits"], best["misses"]) == (20, 20, 0)
    report = (root / "out" / "report.md").read_text()
    assert "Truth: the radar" in report and "on today's own probabilities" in report

    doc = load_thresholds(limits)
    assert doc is not None
    assert onset_rule(doc, 30) == (tuple(best["cell"])[0], 50)
    assert doc["leads"]["30"]["precision"] == 1.0
    assert sorted(doc["leads"]) == ["15", "30"]
    assert limits_match(doc, LoadedModels(
        "radar", "2026-12-28T10:00:00+00:00", "radar", "2026-12-28T11:00:00+00:00"))

    # The single limit set by hand, off the grid: the rule itself is unmoved.
    both = [*args, "--wet-model", str(wet), "--onset-model", str(onset)]
    assert study.main([*both, "--single-pct", "0"]) == 2
    assert study.main([*both, "--single-pct", "45"]) == 0
    by_hand = load_thresholds(limits)
    assert by_hand is not None
    assert onset_rule(by_hand, 30) == (tuple(best["cell"])[0], 45)
    assert by_hand["leads"]["30"]["warnings"] == doc["leads"]["30"]["warnings"]


def test_a_model_of_another_truth_is_refused(tmp_path: Path, capsys):
    gauge = _model_file(tmp_path / "w.json", "wet", None, "2026-09-24T10:00:00+00:00")
    assert study.main([
        "--post-dir", str(tmp_path), "--onset-dir", str(tmp_path),
        "--out-dir", str(tmp_path / "out"), "--truth", "radar",
        "--wet-model", str(gauge)]) == 2
    assert "fitted on the gauge" in capsys.readouterr().err
    assert study.main([
        "--post-dir", str(tmp_path), "--onset-dir", str(tmp_path),
        "--out-dir", str(tmp_path / "out")]) == 2
    assert "--corpus-dir is required" in capsys.readouterr().err
