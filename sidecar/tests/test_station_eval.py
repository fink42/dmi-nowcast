"""F3 — the live gauge scoreboard (``station_eval``).

The step that runs after the push fan-out, samples the national grids at
every rain gauge, runs the same decision engine the subscribers go
through, and appends the result to the corpus.

No STEPS anywhere: the cycle's products are a hand-built
:class:`NationalProducts` over a 4×4 grid with a fake geo, so every
assertion is about the *step* — the guards, the state file, the parquet
merge, the thread it runs on, and the promise that none of it can cost a
radar cycle.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pyarrow")

from dmi_nowcast_core.geo import GridIndex
from dmi_nowcast_core.national import NationalProducts
from dmi_nowcast_sidecar.config import Config
from dmi_nowcast_sidecar.station_eval import (
    StationEvalService,
    append_rows,
    load_points,
    partition_path,
    state_from_json,
    state_path,
    state_to_json,
)

RADAR_TS = datetime(2026, 9, 5, 6, 20, tzinfo=timezone.utc)
GENERATED_AT = RADAR_TS + timedelta(minutes=14)
POINTS = {
    "version": 2,
    "points": [
        {"id": "06180", "lat": 55.614, "lon": 12.6454, "region": "Hovedstaden"},
        {"id": "06120", "lat": 55.4735, "lon": 10.3297, "region": "Syddanmark"},
    ],
}


# ---------------------------------------------------------------------------
# Fixtures — a cycle without a cycle
# ---------------------------------------------------------------------------


class FakeGeo:
    """Maps each station's (lon, lat) to a native index; nothing else."""

    def __init__(self, mapping: dict[tuple[float, float], tuple[float, float]]):
        self._mapping = mapping

    def lonlat_to_grid(self, lon: float, lat: float) -> GridIndex:
        row, col = self._mapping[(round(lon, 4), round(lat, 4))]
        return GridIndex(row=row, col=col)


def _grid(value: float) -> np.ndarray:
    return np.full((4, 4), value, dtype=np.float32)


def _products(p_rain_30: float = 0.9) -> NationalProducts:
    return NationalProducts(
        p_rain={10: _grid(0.1), 20: _grid(0.5), 30: _grid(p_rain_30)},
        eta_min=_grid(25.0),
        intensity_mm_h=_grid(1.8),
        leads_min=(10, 20, 30),
        threshold_mm_h=0.5,
        timestep_min=10.0,
        frame_age_min=14.0,
        downsample_factor=4,
        n_members=24,
    )


def _geo() -> FakeGeo:
    # ×4 downsample: native row 4 → product row 1, native row 8 → row 2.
    # Home rides along because the cycle's point list always starts with
    # it (``compute._serving_points``), so a station's feature row is
    # never at index 0 — a lookup that quietly assumed it would be has to
    # fail here rather than on the VM.
    return FakeGeo({
        (10.32, 55.33): (2.0, 2.0),
        (12.6454, 55.614): (4.0, 4.0),
        (10.3297, 55.4735): (8.0, 8.0),
    })


class Snapshot(tuple):
    """Mirrors ``compute.NationalSnapshot``: a 2-tuple carrying extras."""


def _engine(
    products, *, observed=0.0, forecast=0.0, radar_ts=RADAR_TS, postprocess=None,
):
    snap = Snapshot((products, radar_ts))
    snap.observed_mm_h = None if observed is None else _grid(observed)
    snap.forecast_mm_h = None if forecast is None else {0: _grid(forecast)}
    snap.generated_at_utc = radar_ts + timedelta(minutes=14)
    # ``postprocess_latest`` is what the real ``CycleEngine`` publishes
    # beside the snapshot; None is the deployment with no fitted model,
    # which is what every test written before H-P assumes.
    return SimpleNamespace(
        national_latest=snap, geo=_geo(), postprocess_latest=postprocess,
    )


def _cycle_result(radar_ts=RADAR_TS):
    return SimpleNamespace(
        state=SimpleNamespace(radar=SimpleNamespace(latest_ts=radar_ts)),
        error=None,
    )


@pytest.fixture
def points_file(tmp_path: Path) -> Path:
    path = tmp_path / "station_points.json"
    path.write_text(json.dumps(POINTS))
    return path


@pytest.fixture
def config(tmp_path: Path, points_file: Path) -> Config:
    return Config(
        home={"lat": 55.33, "lon": 10.32},  # type: ignore[arg-type]
        calibration={  # type: ignore[arg-type]
            "curves_path": tmp_path / "curves.json",
            "national_curves_path": tmp_path / "national_curves.json",
        },
        storage={  # type: ignore[arg-type]
            "data_dir": tmp_path / "data",
            "corpus_dir": tmp_path / "corpus",
        },
        lightning={"archive_dir": tmp_path / "strikes"},  # type: ignore[arg-type]
        station_eval={  # type: ignore[arg-type]
            "enabled": True,
            "points_file": str(points_file),
        },
    )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_defaults_are_off_and_carry_the_live_rule(tmp_path: Path) -> None:
    cfg = Config(home={"lat": 55.33, "lon": 10.32})  # type: ignore[arg-type]
    assert cfg.station_eval.enabled is False
    assert cfg.station_eval.points_file is None
    # The QUESTION only. The rule's timing moved to push.* on 2026-09-13,
    # so there is nothing here for the scoreboard and the service to
    # disagree about.
    assert cfg.station_eval.rules.model_dump() == {
        "threshold_pct": 40,
        "lead_min": 30,
    }


@pytest.mark.parametrize("key", ["persistence_obs", "rearm_after_min"])
def test_the_moved_timing_keys_are_refused_loudly(key: str) -> None:
    """An old yaml must fail, not be quietly ignored.

    Nested models ignore unknown keys by default, which is exactly how a
    scoreboard scoring one observation and a service firing on two went
    unnoticed for months. The message names the replacement.
    """
    with pytest.raises(ValueError, match=rf"station_eval\.rules\.{key}"):
        Config(
            home={"lat": 55.33, "lon": 10.32},  # type: ignore[arg-type]
            station_eval={"rules": {key: 3 if key == "persistence_obs" else 90}},  # type: ignore[arg-type]
        )


def test_the_scoreboard_replays_the_push_rule(config: Config) -> None:
    """``_rules()`` is ``push.*``, not a copy of it."""
    config.push.persistence_obs = 3
    config.push.rearm_after_min = 90
    rules = StationEvalService(config, _engine(_products()))._rules()
    assert (rules.persistence_obs, rules.rearm_after_min) == (3, 90)
    # ...and the detection threshold is still the pipeline's one.
    config.forecast.rain_threshold_mm_h = 1.25
    later = StationEvalService(config, _engine(_products()))._rules()
    assert later.raining_now_mm_h == pytest.approx(1.25)


def test_enabled_requires_a_points_file() -> None:
    with pytest.raises(ValueError, match="requires station_eval.points_file"):
        Config(
            home={"lat": 55.33, "lon": 10.32},  # type: ignore[arg-type]
            station_eval={"enabled": True},  # type: ignore[arg-type]
        )


def test_the_public_stack_refuses_to_enable_it(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="server.public_mode"):
        Config(
            home={"lat": 55.33, "lon": 10.32},  # type: ignore[arg-type]
            server={"public_mode": True},  # type: ignore[arg-type]
            station_eval={  # type: ignore[arg-type]
                "enabled": True, "points_file": str(tmp_path / "p.json"),
            },
        )


def test_enabled_requires_a_corpus_dir(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="storage.corpus_dir"):
        Config(
            home={"lat": 55.33, "lon": 10.32},  # type: ignore[arg-type]
            storage={  # type: ignore[arg-type]
                "data_dir": tmp_path / "data", "corpus_dir": None,
            },
            station_eval={  # type: ignore[arg-type]
                "enabled": True, "points_file": str(tmp_path / "p.json"),
            },
        )


def test_lead_must_be_a_served_national_lead(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="national.leads_min"):
        Config(
            home={"lat": 55.33, "lon": 10.32},  # type: ignore[arg-type]
            storage={  # type: ignore[arg-type]
                "data_dir": tmp_path / "data", "corpus_dir": tmp_path / "corpus",
            },
            station_eval={  # type: ignore[arg-type]
                "enabled": True,
                "points_file": str(tmp_path / "p.json"),
                "rules": {"lead_min": 35},
            },
        )


# ---------------------------------------------------------------------------
# Points + state persistence
# ---------------------------------------------------------------------------


def test_load_points_reads_the_v2_file(points_file: Path) -> None:
    points = load_points(points_file)
    assert [p["id"] for p in points] == ["06180", "06120"]
    assert points[0]["lat"] == pytest.approx(55.614)


def test_load_points_rejects_another_version(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"version": 1, "points": POINTS["points"]}))
    with pytest.raises(ValueError, match="version-2"):
        load_points(path)


def test_state_json_round_trips(config: Config) -> None:
    from dmi_nowcast_sidecar.push.engine import SubState

    original = SubState(
        armed=False,
        streak=3,
        below_since_utc=RADAR_TS - timedelta(minutes=30),
        last_eval_radar_ts=RADAR_TS,
    )
    assert state_from_json(state_to_json(original)) == original
    # Anything unreadable restarts armed rather than raising.
    assert state_from_json(None).armed is True
    assert state_from_json("garbage").streak == 0


def test_state_json_carries_the_all_clear_memory(config: Config) -> None:
    from dmi_nowcast_sidecar.push.engine import SubState

    original = SubState(
        armed=False, streak=0,
        below_since_utc=RADAR_TS - timedelta(minutes=10),
        last_eval_radar_ts=RADAR_TS,
        notified=True, below_streak=2, all_clear_sent=True,
    )
    assert state_from_json(state_to_json(original)) == original
    # A file written before the all-clear loads with the inert defaults.
    old = {
        "armed": False, "streak": 1, "below_since_utc": None,
        "last_eval_radar_ts": RADAR_TS.isoformat(),
    }
    loaded = state_from_json(old)
    assert (loaded.notified, loaded.below_streak, loaded.all_clear_sent) == (
        False, 0, False,
    )


def test_the_scoreboard_takes_the_all_clear_from_push(config: Config) -> None:
    config.push.allclear_enabled = False
    config.push.allclear_readings = 4
    rules = StationEvalService(config, _engine(_products()))._rules()
    assert (rules.allclear_enabled, rules.allclear_readings) == (False, 4)


async def test_state_survives_a_restart(config: Config) -> None:
    service = StationEvalService(config, _engine(_products()))
    await service.after_cycle(_cycle_result())
    saved = json.loads(state_path(config).read_text())
    assert saved["version"] == 1
    assert set(saved["stations"]) == {"06180", "06120"}
    assert saved["stations"]["06180"]["armed"] is False  # it fired

    # A fresh process reads the file instead of starting armed, so the
    # subscription is not re-notified on the next frame.
    later = RADAR_TS + timedelta(minutes=10)
    reborn = StationEvalService(config, _engine(_products(), radar_ts=later))
    await reborn.after_cycle(_cycle_result(later))
    rows = _read_partition(config, later)
    second = [r for r in rows if r["radar_ts"] == later]
    assert {r["action"] for r in second} == {"none"}
    assert all(r["armed_after"] is False for r in second)


# ---------------------------------------------------------------------------
# The step
# ---------------------------------------------------------------------------


def _read_partition(config: Config, instant=RADAR_TS) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(partition_path(config, instant)).to_pylist()


async def test_the_observation_is_read_at_the_station_itself(
    config: Config,
) -> None:
    """The native field wins over the product grid: ``observed_mm_h`` is the
    1 km disc around the gauge."""
    engine = _engine(_products(), observed=0.0)
    native = np.zeros((16, 16), np.float32)
    native[2:6, 2:6] = 3.0                      # around 06180 at (4, 4)
    engine.national_latest.rain_mm_h = native
    engine.national_latest.pixel_km = 0.5
    await StationEvalService(config, engine).after_cycle(_cycle_result())
    rows = {r["station_id"]: r["observed_mm_h"] for r in _read_partition(config)}
    assert rows == {"06180": pytest.approx(3.0), "06120": pytest.approx(0.0)}


async def test_the_step_appends_one_row_per_station(config: Config) -> None:
    service = StationEvalService(config, _engine(_products(), observed=0.0))
    await service.after_cycle(_cycle_result())

    # Review R5: a day file, not the month partition.
    assert partition_path(config, RADAR_TS) == (
        Path(config.storage.corpus_dir) / "stations" / "eval" / "2026"
        / "09_05.parquet"
    )
    rows = _read_partition(config)
    assert len(rows) == 2
    row = [r for r in rows if r["station_id"] == "06180"][0]
    assert row["radar_ts"] == RADAR_TS
    assert row["generated_at"] == GENERATED_AT
    assert row["p_rain"] == pytest.approx(0.9)     # the rule's lead, 30 min
    # ... and every served lead beside it, from the same sample_point call.
    assert row["p_rain_10"] == pytest.approx(0.1)
    assert row["p_rain_20"] == pytest.approx(0.5)
    assert row["p_rain_30"] == pytest.approx(0.9)
    assert row["eta_min"] == pytest.approx(25.0)
    assert row["intensity_mm_h"] == pytest.approx(1.8)
    assert row["observed_mm_h"] == pytest.approx(0.0)
    assert row["forecast_now_mm_h"] == pytest.approx(0.0)
    # 0.9 over the 40 % threshold, persistence 1, dry at the point → a push.
    assert row["action"] == "notify"
    assert row["armed_after"] is False
    assert row["streak_after"] == 1
    assert service.last_summary["stations"] == 2


async def test_observed_rain_at_the_point_silences_the_warning(
    config: Config,
) -> None:
    service = StationEvalService(config, _engine(_products(), observed=2.0))
    await service.after_cycle(_cycle_result())
    rows = _read_partition(config)
    assert {r["action"] for r in rows} == {"already_raining"}


async def test_a_below_threshold_probability_does_nothing(config: Config) -> None:
    service = StationEvalService(config, _engine(_products(p_rain_30=0.2)))
    await service.after_cycle(_cycle_result())
    rows = _read_partition(config)
    assert {r["action"] for r in rows} == {"none"}
    assert all(r["armed_after"] is True for r in rows)


async def test_the_append_is_idempotent_on_radar_ts_and_station(
    config: Config,
) -> None:
    service = StationEvalService(config, _engine(_products()))
    await service.after_cycle(_cycle_result())
    assert len(_read_partition(config)) == 2

    # Re-writing the same frame must correct the rows, never double them.
    append_rows(
        partition_path(config, RADAR_TS),
        [_row("06180", RADAR_TS, action="notify")],
    )
    rows = _read_partition(config)
    assert len(rows) == 2
    assert {(r["radar_ts"], r["station_id"]) for r in rows} == {
        (RADAR_TS, "06180"), (RADAR_TS, "06120"),
    }


async def test_a_restart_does_not_overwrite_the_last_frames_actions(
    config: Config,
) -> None:
    """Review R5: the frame the previous process scored stays as scored.

    A fresh process's first cycle used to re-evaluate the last frame; the
    engine, idempotent on ``last_eval_radar_ts``, answered ``none`` for
    every station, and the append replaced the stored ``notify`` with it.
    The marker is now seeded from the persisted state, so the frame is
    skipped — and the NEXT frame is still evaluated normally.
    """
    service = StationEvalService(config, _engine(_products()))
    await service.after_cycle(_cycle_result())
    assert {r["action"] for r in _read_partition(config)} == {"notify"}

    reborn = StationEvalService(config, _engine(_products()))
    await reborn.after_cycle(_cycle_result())
    assert reborn.last_summary is None
    assert {r["action"] for r in _read_partition(config)} == {"notify"}

    later = RADAR_TS + timedelta(minutes=10)
    reborn.engine = _engine(_products(), radar_ts=later)
    await reborn.after_cycle(_cycle_result(later))
    assert reborn.last_summary is not None
    assert reborn.last_summary["radar_ts"] == later.isoformat()


async def test_rows_from_two_frames_accumulate_in_one_month(
    config: Config,
) -> None:
    service = StationEvalService(config, _engine(_products()))
    await service.after_cycle(_cycle_result())
    later = RADAR_TS + timedelta(minutes=10)
    service.engine = _engine(_products(), radar_ts=later)
    await service.after_cycle(_cycle_result(later))
    rows = _read_partition(config, later)
    assert len(rows) == 4
    assert [r["radar_ts"] for r in rows] == sorted(r["radar_ts"] for r in rows)


async def test_a_repeated_radar_frame_is_not_evaluated_twice(
    config: Config,
) -> None:
    """Half the cycles re-emit the previous frame; a streak must not move."""
    service = StationEvalService(config, _engine(_products(p_rain_30=0.5)))
    await service.after_cycle(_cycle_result())
    first = service.last_summary
    await service.after_cycle(_cycle_result())      # same radar_ts
    assert service.last_summary is first
    rows = _read_partition(config)
    assert len(rows) == 2


async def test_products_from_another_frame_are_refused(config: Config) -> None:
    stale = RADAR_TS - timedelta(minutes=10)
    service = StationEvalService(config, _engine(_products(), radar_ts=stale))
    await service.after_cycle(_cycle_result(RADAR_TS))
    assert service.last_summary is None
    assert not partition_path(config, RADAR_TS).exists()


async def test_no_national_products_is_a_skip_not_a_failure(
    config: Config,
) -> None:
    service = StationEvalService(
        config, SimpleNamespace(national_latest=None, geo=None),
    )
    await service.after_cycle(_cycle_result())
    assert service.last_summary is None


async def test_public_mode_is_refused_at_run_time_too(config: Config) -> None:
    # Config already refuses the combination; the step checks again so a
    # future wiring change cannot start writing a corpus on the public box.
    config.server.public_mode = True
    service = StationEvalService(config, _engine(_products()))
    await service.after_cycle(_cycle_result())
    assert service.last_summary is None
    assert not state_path(config).exists()


async def test_disabled_does_nothing(config: Config) -> None:
    config.station_eval.enabled = False
    service = StationEvalService(config, _engine(_products()))
    await service.after_cycle(_cycle_result())
    assert service.last_summary is None


async def test_a_failure_inside_the_step_never_reaches_the_cycle(
    config: Config, monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = StationEvalService(config, _engine(_products()))

    def boom(*args, **kwargs):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(service, "_evaluate_and_append", boom)
    await service.after_cycle(_cycle_result())      # must not raise
    assert service.last_summary is None
    # And the frame is not marked evaluated, so a later retry can still run.
    assert service._last_radar_ts is None


async def test_a_missing_points_file_is_survivable(config: Config) -> None:
    config.station_eval.points_file = Path("/nonexistent/points.json")
    service = StationEvalService(config, _engine(_products()))
    await service.after_cycle(_cycle_result())
    assert service.last_summary is None


async def test_all_the_blocking_work_runs_off_the_event_loop(
    config: Config, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sampling, the parquet rewrite and the state write are executor work."""
    service = StationEvalService(config, _engine(_products()))
    seen: list[bool] = []
    original = service._evaluate_and_append

    def spy(*args, **kwargs):
        seen.append(threading.current_thread() is threading.main_thread())
        return original(*args, **kwargs)

    monkeypatch.setattr(service, "_evaluate_and_append", spy)
    await service.after_cycle(_cycle_result())
    assert seen == [False], "the blocking work ran on the event loop thread"


async def test_every_cycle_evaluates_on_the_same_worker_thread(
    config: Config, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One thread for the life of the process, not one per cycle.

    This step is the second of Phase F's two new blocking callers, and the
    reason the shared executor started growing workers beside the radar
    cycle. glibc charges a thread's high-water mark to that thread for
    ever, so the scoreboard must land on its own worker every time — see
    :mod:`dmi_nowcast_sidecar.workers`.
    """
    service = StationEvalService(config, _engine(_products()))
    seen: list[int] = []
    original = service._evaluate_and_append

    def spy(*args, **kwargs):
        seen.append(threading.get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(service, "_evaluate_and_append", spy)
    for cycle in range(12):
        radar_ts = RADAR_TS + timedelta(minutes=10 * cycle)
        service.engine = _engine(_products(), radar_ts=radar_ts)
        await service.after_cycle(_cycle_result(radar_ts))

    assert len(seen) == 12, "some cycles never reached the blocking step"
    assert len(set(seen)) == 1


# ---------------------------------------------------------------------------
# The partition merge, on its own
# ---------------------------------------------------------------------------


def _row(station: str, ts: datetime, action: str = "none") -> dict:
    return {
        "radar_ts": ts,
        "generated_at": ts + timedelta(minutes=14),
        "station_id": station,
        "p_rain": 0.5,
        "eta_min": None,
        "intensity_mm_h": None,
        "observed_mm_h": None,
        "forecast_now_mm_h": None,
        "action": action,
        "armed_after": True,
        "streak_after": 0,
    }


def test_append_rows_replaces_the_key_and_sorts(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    path = tmp_path / "09.parquet"
    later = RADAR_TS + timedelta(minutes=10)
    append_rows(path, [_row("06180", later), _row("06180", RADAR_TS)])
    append_rows(path, [_row("06180", RADAR_TS, action="notify")])
    rows = pq.read_table(path).to_pylist()
    assert len(rows) == 2
    assert [r["radar_ts"] for r in rows] == [RADAR_TS, later]
    assert rows[0]["action"] == "notify"       # rewritten, not duplicated


def test_append_rows_replaces_a_corrupt_partition(tmp_path: Path) -> None:
    path = tmp_path / "09.parquet"
    path.write_bytes(b"not a parquet file")
    assert append_rows(path, [_row("06180", RADAR_TS)]) == 1


def test_append_rows_writes_atomically(tmp_path: Path) -> None:
    path = tmp_path / "09.parquet"
    append_rows(path, [_row("06180", RADAR_TS)])
    # No temp files left behind for a reader to trip over.
    assert [p.name for p in tmp_path.iterdir()] == ["09.parquet"]


def test_append_rows_merges_without_materialising_python_rows(
    tmp_path: Path,
) -> None:
    """The month must never be turned into row dicts to drop a key.

    The natural spelling of this merge — ``to_pylist``, a set of key
    tuples, a comprehension, ``decision_table`` to rebuild — costs
    O(month) Python objects every ten minutes for the life of the month.
    Measured at end-of-month size (430k rows): 3.6 s of blocking work and
    a 449 MB peak of Python objects, against 0.2 s and 9 MB for the join;
    glibc hands neither back.

    Pinned by ``tracemalloc``, which counts exactly the allocations at
    issue (Python objects, not Arrow's own pool): merging one frame into
    a 20 000-row partition peaks at ~2 MB the vectorised way and ~16 MB
    the row-dict way, so a ceiling of 6 MB separates them with room for
    interpreter noise on either side.
    """
    import tracemalloc

    path = tmp_path / "09.parquet"
    stations = [f"0{6000 + i}" for i in range(100)]
    append_rows(path, [
        _row(station, RADAR_TS + timedelta(minutes=10 * frame))
        for frame in range(200)
        for station in stations
    ])

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        merged = append_rows(
            path, [_row(station, RADAR_TS, action="notify") for station in stations],
        )
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert merged == 20_000  # replaced its keys, did not append them
    assert peak < 6_000_000, (
        f"the merge allocated {peak / 1e6:.1f} MB of Python objects; "
        "the partition is being materialised as row dicts again"
    )


def test_append_rows_grows_by_the_new_keys_only_over_many_cycles(
    tmp_path: Path,
) -> None:
    """The collection on disk stays bounded by (frames × stations), not by cycles.

    Twenty cycles over five stations, each re-emitting the previous frame
    before writing a new one — the live shape, since fullRange composites
    land every ~10 min and the cycle fires every 5. A merge that appended
    instead of replacing would end at 200 rows.
    """
    import pyarrow.parquet as pq

    path = tmp_path / "09.parquet"
    stations = ["06180", "06120", "06031", "06074", "06119"]
    for cycle in range(20):
        ts = RADAR_TS + timedelta(minutes=10 * cycle)
        append_rows(path, [_row(s, ts) for s in stations])
        append_rows(path, [_row(s, ts, action="notify") for s in stations])

    table = pq.read_table(path)
    assert table.num_rows == 20 * len(stations)
    assert set(table.column("action").to_pylist()) == {"notify"}


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


async def test_after_cycle_hooks_run_in_order_and_are_isolated() -> None:
    from dmi_nowcast_sidecar.app import _build_after_cycle

    calls: list[str] = []

    class Hook:
        def __init__(self, name: str, fail: bool = False) -> None:
            self.name, self.fail = name, fail

        async def after_cycle(self, result) -> None:
            calls.append(self.name)
            if self.fail:
                raise RuntimeError("boom")

    assert _build_after_cycle(None, None) is None
    chained = _build_after_cycle(Hook("push", fail=True), Hook("station_eval"))
    await chained(_cycle_result())
    # Push runs first, and its failure does not cost the scoreboard its turn.
    assert calls == ["push", "station_eval"]


def test_app_builds_the_service_when_enabled(config: Config) -> None:
    from dmi_nowcast_sidecar.app import create_app

    app = create_app(config, auto_start_scheduler=False)
    assert isinstance(app.state.station_eval_service, StationEvalService)


def test_app_leaves_it_none_when_disabled(config: Config) -> None:
    from dmi_nowcast_sidecar.app import create_app

    config.station_eval.enabled = False
    app = create_app(config, auto_start_scheduler=False)
    assert app.state.station_eval_service is None


# ---------------------------------------------------------------------------
# Per-lead probability columns
# ---------------------------------------------------------------------------


async def test_the_live_step_writes_the_cycles_own_lead_columns(
    config: Config,
) -> None:
    from dmi_nowcast_core.warning_score import decision_columns

    from dmi_nowcast_sidecar.station_eval import extra_schema

    service = StationEvalService(config, _engine(_products()))
    await service.after_cycle(_cycle_result())
    rows = _read_partition(config)
    # The products serve 10/20/30, so those are the columns written — not
    # the module default, which would invent leads this cycle never had.
    # Since Phase H the post-processing columns ride along on the same
    # lead set, for the same reason.
    assert set(rows[0]) == (
        set(decision_columns((10, 20, 30)))
        | set(extra_schema((10, 20, 30)).names)
    )


def test_append_rows_merges_into_a_partition_without_the_new_columns(
    tmp_path: Path,
) -> None:
    """A month started before the per-lead columns must keep accepting rows."""
    import pyarrow.parquet as pq

    from dmi_nowcast_core.warning_score import (
        DECISION_COLUMNS,
        decision_table,
    )
    from dmi_nowcast_sidecar.station_eval import extra_schema

    path = tmp_path / "09.parquet"
    old = decision_table([_row("06180", RADAR_TS)], leads_min=())
    assert tuple(old.schema.names) == DECISION_COLUMNS
    pq.write_table(old, path)

    later = RADAR_TS + timedelta(minutes=10)
    n = append_rows(
        path, [{**_row("06120", later), "p_rain_30": 0.9}], leads_min=(30,),
    )
    assert n == 2
    rows = pq.read_table(path).to_pylist()
    assert tuple(pq.read_table(path).schema.names) == (
        DECISION_COLUMNS + ("p_rain_30",) + tuple(extra_schema((30,)).names)
    )
    by_station = {r["station_id"]: r for r in rows}
    assert by_station["06180"]["p_rain_30"] is None      # backfilled unknown
    assert by_station["06120"]["p_rain_30"] == pytest.approx(0.9)


async def test_a_row_names_the_models_behind_its_probabilities(
    config: Config, tmp_path: Path,
) -> None:
    """Null for a model that was not there, and in every older row."""
    import pyarrow.parquet as pq

    path = partition_path(config, RADAR_TS)
    earlier = RADAR_TS - timedelta(minutes=10)
    append_rows(path, [_row("06180", earlier)], (10, 20, 30))
    old = pq.read_table(path).drop_columns(["model_wet", "model_onset"])
    pq.write_table(old, path)

    cycle = _cycle_postprocess(_postprocess_table(tmp_path))
    service = StationEvalService(config, _engine(_products(), postprocess=cycle))
    await service.after_cycle(_cycle_result())
    rows = {(r["radar_ts"], r["station_id"]): r for r in _read_partition(config)}
    assert len(rows) == 3
    assert rows[RADAR_TS, "06180"]["model_wet"] == cycle.fitted_at_utc is not None
    assert rows[RADAR_TS, "06180"]["model_onset"] is None
    assert rows[earlier, "06180"]["model_wet"] is None


def test_append_rows_keeps_a_lead_the_partition_already_had(
    tmp_path: Path,
) -> None:
    """A narrowed config must not silently drop a column already on disk."""
    import pyarrow.parquet as pq

    from dmi_nowcast_core.warning_score import decision_table

    path = tmp_path / "09.parquet"
    pq.write_table(
        decision_table(
            [{**_row("06180", RADAR_TS), "p_rain_45": 0.4, "p_rain_30": 0.7}],
            leads_min=(30, 45),
        ),
        path,
    )
    later = RADAR_TS + timedelta(minutes=10)
    append_rows(
        path, [{**_row("06120", later), "p_rain_30": 0.2}], leads_min=(30,),
    )
    rows = {r["station_id"]: r for r in pq.read_table(path).to_pylist()}
    assert rows["06180"]["p_rain_45"] == pytest.approx(0.4)
    assert rows["06120"]["p_rain_45"] is None


# ---------------------------------------------------------------------------
# The threshold: the served table, not a constant
# ---------------------------------------------------------------------------


class TestServedThreshold:
    """The virtual subscribers warn at the percent the real ones do.

    The module's own promise is that "the scoreboard measures the rule the
    SERVICE runs". Until the table reached this step that was false in the
    one place it matters most: the service warns at the nightly fitted
    pick for a subscriber's horizon, and this warned at a constant 40 %.
    Nationally the difference was 6 912 warnings at FAR 0.86 against a
    served rule that measures POD 0.35 / precision 0.31.
    """

    @staticmethod
    def _table(pct: int | None, *, lead: int = 30):
        """A stand-in for ``push.thresholds.ThresholdTable``.

        A stub rather than the real class because what is under test is
        the wiring — that this step asks, asks for ITS lead, and asks once
        per cycle — not the table's own file handling, which
        ``test_push_threshold_table.py`` owns.
        """
        class _Table:
            def __init__(self) -> None:
                self.reloads = 0
                self.asked: list[object] = []

            def maybe_reload(self) -> bool:
                self.reloads += 1
                return False

            def effective(self, lead_min):
                self.asked.append(lead_min)
                if pct is None:
                    return 40, "fallback"
                return pct, "table"

        return _Table()

    async def test_the_table_decides_when_one_is_given(
        self, config: Config,
    ) -> None:
        """p_rain_30 is 0.9: over 40 %, under 95 %. The table wins."""
        table = self._table(95)
        service = StationEvalService(
            config, _engine(_products(0.9)), thresholds=table,
        )
        await service.after_cycle(_cycle_result())

        assert table.reloads == 1
        assert table.asked == [30]        # the scoreboard's own lead
        summary = service.last_summary
        assert summary["threshold_pct"] == 95
        assert summary["threshold_source"] == "table"
        # Nothing fired, because 0.9 is under the served 95 %.
        assert summary["actions"].get("notify") is None
        rows = _read_partition(config)
        assert {r["threshold_pct"] for r in rows} == {95}
        assert {r["action"] for r in rows} == {"none"}

    async def test_without_a_table_the_configured_percent_stands(
        self, config: Config,
    ) -> None:
        """A deployment with no fitted table is the rule that shipped."""
        service = StationEvalService(config, _engine(_products(0.9)))
        await service.after_cycle(_cycle_result())

        summary = service.last_summary
        assert summary["threshold_pct"] == 40
        assert summary["threshold_source"] == "config"
        rows = _read_partition(config)
        assert {r["threshold_pct"] for r in rows} == {40}
        # 0.9 clears 40 % at one observation of persistence.
        assert {r["action"] for r in rows} == {"notify"}

    async def test_a_table_that_cannot_answer_costs_a_log_line_not_a_cycle(
        self, config: Config,
    ) -> None:
        """Never cost a cycle: the step's rule everywhere else too."""
        class _Broken:
            def maybe_reload(self):
                raise OSError("the volume went away")

            def effective(self, lead_min):  # pragma: no cover — never reached
                raise AssertionError

        service = StationEvalService(
            config, _engine(_products(0.9)), thresholds=_Broken(),
        )
        await service.after_cycle(_cycle_result())

        summary = service.last_summary
        assert summary["threshold_pct"] == 40
        assert summary["threshold_source"] == "config"
        assert len(_read_partition(config)) == 2

    async def test_a_refit_reaches_the_next_cycle_without_a_restart(
        self, config: Config,
    ) -> None:
        """The table is asked once per cycle, so tonight's fit lands tomorrow."""
        table = self._table(95)
        service = StationEvalService(
            config, _engine(_products(0.9)), thresholds=table,
        )
        await service.after_cycle(_cycle_result())
        assert service.last_summary["threshold_pct"] == 95

        # The nightly fit replaces the file; the table's own reload is
        # what picks it up, and this step asks again next cycle.
        later = RADAR_TS + timedelta(minutes=10)
        table.effective = lambda lead_min: (25, "table")  # type: ignore[method-assign]
        service.engine = _engine(_products(0.9), radar_ts=later)
        await service.after_cycle(_cycle_result(later))

        assert service.last_summary["threshold_pct"] == 25
        rows = _read_partition(config, later)
        by_ts = {}
        for row in rows:
            by_ts.setdefault(row["radar_ts"], set()).add(row["threshold_pct"])
        assert by_ts[RADAR_TS] == {95}
        assert by_ts[later] == {25}


# ---------------------------------------------------------------------------
# The post-processing columns on a live row (Phase H, H-P)
# ---------------------------------------------------------------------------
#
# The nightly refit trains on live rows and replay rows as one table, which
# is only true while a live row carries the twenty feature columns and the
# ``p_post_<lead>`` the decision was taken on. It stopped being true
# silently — the columns were in the schema and null in every row — so the
# tests below assert VALUES, not names, and they do it across the second
# cycle of a month, because that is the shape production is in every
# minute except the first one of the month.

NATIVE_PX = 16                 # a 4×4 product grid at downsample 4
FEATURE_LEADS = (10, 20, 30)   # what ``_products`` serves
#: The three points the cycle scores, in ``_serving_points`` order.
CYCLE_POINTS: tuple[tuple[float, float], ...] = (
    (55.33, 10.32),            # home, always first
    (55.614, 12.6454),         # 06180
    (55.4735, 10.3297),        # 06120
)
#: The features the module promises a live row carries, one per kind: a
#: per-lead raw fraction, a grid-derived scalar, the two cycle scalars a
#: reader can check by eye, and the model's own answer.
FEATURE_PROBE = (
    "raw_frac_30", "obs_max_5km_mm_h", "season", "hour_utc",
    "station_radar_km", "p_post_30",
)


def _native_rain() -> np.ndarray:
    """A wet band over every point, NaN in the far south (to exercise it)."""
    field = np.zeros((NATIVE_PX, NATIVE_PX), dtype=np.float32)
    field[1:12, :] = 3.5
    field[14:, :] = np.nan
    return field


def _native_flow() -> tuple[np.ndarray, np.ndarray]:
    """A uniform south-easterly drift of 2 px per frame."""
    vy = np.full((NATIVE_PX, NATIVE_PX), 2.0, dtype=np.float32)
    vx = np.full((NATIVE_PX, NATIVE_PX), 1.5, dtype=np.float32)
    return vy, vx


def _postprocess_model():
    """A model fitted on noise. Only its SHAPE reaches the assertions."""
    from dmi_nowcast_core import postprocess as pp

    rng = np.random.default_rng(11)
    n = 400
    signal = rng.random(n)
    rows: dict[str, object] = {
        name: rng.random(n) * 5.0
        for name in pp.DESIGN_SOURCE_COLUMNS if name != "hour_utc"
    }
    for lead in FEATURE_LEADS:
        rows[pp.raw_fraction_column(lead)] = signal
    rows["hour_utc"] = rng.integers(0, 24, n).astype(float)
    rows["season"] = np.where(signal > 0.5, "summer", "winter").astype("<U8")
    truth = {
        lead: ((signal > 0.5).astype(float), np.ones(n, dtype=bool))
        for lead in FEATURE_LEADS
    }
    return pp.fit_postprocess(
        rows, truth, FEATURE_LEADS, l2=1.0, design_leads=FEATURE_LEADS,
        fitted_at=datetime(2026, 9, 11, 3, 40, tzinfo=timezone.utc),
    )


def _postprocess_table(tmp_path: Path):
    """A loaded :class:`PostprocessTable` — the real read path, from a file."""
    from dmi_nowcast_sidecar.push.postprocess import PostprocessTable

    path = tmp_path / "postprocess.json"
    path.write_text(_postprocess_model().dumps())
    table = PostprocessTable(path)
    table.load()
    assert table.active
    return table


def _cycle_postprocess(table, *, radar_ts=RADAR_TS, products=None):
    """What ``CycleEngine._publish_postprocess`` publishes, assembled by hand.

    The real ``build_cycle_postprocess`` over the real
    ``station_features`` / ``feature_row`` / ``_read_points``, for the real
    point list (home first, then both stations) — so the only thing this
    stands in for is the cycle that produced the grids.
    """
    from dmi_nowcast_core import postprocess as pp
    from dmi_nowcast_core.product_pairs import nearest_radar_km
    from dmi_nowcast_sidecar import compute as compute_mod
    from dmi_nowcast_sidecar.push.postprocess import (
        build_cycle_postprocess,
        point_key,
    )

    products = _products() if products is None else products
    generated_at = radar_ts + timedelta(minutes=14)
    geo = _geo()
    native = [geo.lonlat_to_grid(lon, lat) for lat, lon in CYCLE_POINTS]
    point_products = compute_mod._read_points(products, native)
    assert point_products is not None
    observed = np.full(products.eta_min.shape, 0.2, dtype=np.float32)
    shared = []
    for pixel in point_products.pixels:
        assert pixel is not None
        row, col = pixel
        shared.append({
            "observed_mm_h": float(observed[row, col]),
            "eta_min": float(products.eta_min[row, col]),
            "intensity_mm_h": float(products.intensity_mm_h[row, col]),
        })
    vy, vx = _native_flow()
    grid_features = pp.station_features(
        _native_rain(), vy, vx,
        np.array([idx.row for idx in native], dtype=np.float64),
        np.array([idx.col for idx in native], dtype=np.float64),
        pixel_km=0.5, dt_min=10.0,
        bulk_vy=2.0, bulk_vx=1.5, stalled_share=0.011,
    )
    return build_cycle_postprocess(
        table,
        radar_ts_utc=radar_ts,
        generated_at_utc=generated_at,
        keys=[point_key(lat, lon) for lat, lon in CYCLE_POINTS],
        grid_features=grid_features,
        raw_fractions=point_products.raw_fractions,
        shared=shared,
        station_radar_km=[
            nearest_radar_km(lat, lon) for lat, lon in CYCLE_POINTS
        ],
        leads=products.leads_min,
        season=pp.season_of_month(generated_at.month),
        hour_utc=generated_at.hour,
        frame_age_min=14.0,
    )


def _eval_dir(config: Config) -> Path:
    return Path(config.storage.corpus_dir) / "stations" / "eval"


async def test_a_live_row_carries_the_cycles_features_and_p_post(
    config: Config, tmp_path: Path,
) -> None:
    """One cycle: every probe column has a value, for both stations."""
    cycle = _cycle_postprocess(_postprocess_table(tmp_path))
    assert cycle.active and cycle.leads == FEATURE_LEADS

    service = StationEvalService(
        config, _engine(_products(), postprocess=cycle),
    )
    await service.after_cycle(_cycle_result())

    rows = {r["station_id"]: r for r in _read_partition(config)}
    assert set(rows) == {"06180", "06120"}
    for station, row in rows.items():
        missing = [name for name in FEATURE_PROBE if row[name] is None]
        assert not missing, f"{station} lost {missing}"
    assert service.last_summary["rows_with_features"] == 2
    assert service.last_summary["rows_without_features"] == 0


async def test_the_months_rewrite_keeps_every_rows_features(
    config: Config, tmp_path: Path,
) -> None:
    """The second cycle of a month must not null the first cycle's features.

    The regression that cost eight days of live rows: ``append_rows``
    read-modify-writes the month partition, and the conform step that is
    supposed to carry the additive columns across the rewrite was reading
    them out of a table ``align_decision_table`` had already stripped. So
    the first cycle of a month wrote features and every cycle after it
    erased them — the incoming rows AND every row already on disk.
    """
    table = _postprocess_table(tmp_path)
    service = StationEvalService(
        config, _engine(_products(), postprocess=_cycle_postprocess(table)),
    )
    await service.after_cycle(_cycle_result())

    later = RADAR_TS + timedelta(minutes=10)
    service.engine = _engine(
        _products(), radar_ts=later,
        postprocess=_cycle_postprocess(table, radar_ts=later),
    )
    await service.after_cycle(_cycle_result(later))

    rows = _read_partition(config, later)
    assert len(rows) == 4        # two stations × two frames, one file
    for row in rows:
        missing = [name for name in FEATURE_PROBE if row[name] is None]
        assert not missing, (
            f"{row['station_id']} at {row['radar_ts']} lost {missing}"
        )


def test_append_rows_keeps_the_features_of_a_month_already_on_disk(
    tmp_path: Path,
) -> None:
    """The same regression at the merge itself, without a cycle in the way."""
    import pyarrow.parquet as pq

    def row(station: str, ts: datetime) -> dict:
        return {
            **_row(station, ts),
            "threshold_pct": 40,
            "raw_frac_30": 0.81,
            "obs_max_5km_mm_h": 3.5,
            "season": "summer",
            "hour_utc": 6,
            "station_radar_km": 33.0,
            "p_post_30": 0.62,
        }

    path = tmp_path / "09.parquet"
    append_rows(path, [row("06180", RADAR_TS)], leads_min=(30,))
    later = RADAR_TS + timedelta(minutes=10)
    append_rows(path, [row("06120", later)], leads_min=(30,))

    rows = {r["station_id"]: r for r in pq.read_table(path).to_pylist()}
    for station in ("06180", "06120"):
        assert rows[station]["raw_frac_30"] == pytest.approx(0.81)
        assert rows[station]["obs_max_5km_mm_h"] == pytest.approx(3.5)
        assert rows[station]["season"] == "summer"
        assert rows[station]["hour_utc"] == 6
        assert rows[station]["station_radar_km"] == pytest.approx(33.0)
        assert rows[station]["p_post_30"] == pytest.approx(0.62)


async def test_the_nightly_loaders_see_the_live_features_and_p_post(
    config: Config, tmp_path: Path,
) -> None:
    """Both loaders the nightly fit reads through must see the values.

    ``load_decisions`` aligns every file to the shared schema, which drops
    the additive columns unless they are asked for by name; the sweep asks
    for ``p_post_<lead>``. ``load_probabilities`` is the Arrow path Layer B
    and the refit use. A row that survives the writer and dies in a loader
    is the same outage with a different file:line.
    """
    from dmi_nowcast_core import postprocess as core_pp
    from dmi_nowcast_sidecar.decision_rows import load_probabilities
    from dmi_nowcast_sidecar.threshold_sweep import load_decisions

    table = _postprocess_table(tmp_path)
    service = StationEvalService(
        config, _engine(_products(), postprocess=_cycle_postprocess(table)),
    )
    await service.after_cycle(_cycle_result())
    later = RADAR_TS + timedelta(minutes=10)
    service.engine = _engine(
        _products(), radar_ts=later,
        postprocess=_cycle_postprocess(table, radar_ts=later),
    )
    await service.after_cycle(_cycle_result(later))

    rows, leads, counts = load_decisions(
        [_eval_dir(config)], leads_min=FEATURE_LEADS,
        extra_columns=["p_post_30"],
    )
    assert counts["rows"] == 4 and leads == FEATURE_LEADS
    assert all(row["p_post_30"] is not None for row in rows)

    loaded = load_probabilities(
        [_eval_dir(config)], (30,),
        column_for=core_pp.post_column,
        extra_columns=["raw_frac_30", "obs_max_5km_mm_h", "station_radar_km"],
    )
    assert loaded["rows"] == 4
    assert np.isfinite(loaded["p"][30]).all()
    for name in ("raw_frac_30", "obs_max_5km_mm_h", "station_radar_km"):
        assert np.isfinite(loaded["extra"][name]).all(), name


class TestTheLogSaysWhenAFeatureRowIsMissing:
    """A row without features is written, counted, and given a reason.

    The contract is unchanged — the scoreboard never costs a cycle, so a
    missing feature table still produces a decision row. What changed is
    that it can no longer be silent: eight days of null columns went
    unnoticed because nothing in the cycle's own log line mentioned them.
    """

    async def test_no_model_writes_rows_and_counts_them_as_featureless(
        self, config: Config,
    ) -> None:
        import structlog.testing

        service = StationEvalService(config, _engine(_products()))
        with structlog.testing.capture_logs() as logs:
            await service.after_cycle(_cycle_result())

        assert len(_read_partition(config)) == 2      # still written
        summary = service.last_summary
        assert summary["rows_with_features"] == 0
        assert summary["rows_without_features"] == 2
        reasons = [
            e["reason"] for e in logs if e["event"] == "station_eval_no_features"
        ]
        assert reasons == ["no_postprocess_object"]

    async def test_a_stamp_from_another_frame_is_refused_and_named(
        self, config: Config, tmp_path: Path,
    ) -> None:
        """One frame's features must never be stamped with another's."""
        import structlog.testing

        stale = _cycle_postprocess(
            _postprocess_table(tmp_path), radar_ts=RADAR_TS - timedelta(minutes=10),
        )
        service = StationEvalService(
            config, _engine(_products(), postprocess=stale),
        )
        with structlog.testing.capture_logs() as logs:
            await service.after_cycle(_cycle_result())

        rows = _read_partition(config)
        assert len(rows) == 2
        assert all(row["raw_frac_30"] is None for row in rows)
        assert service.last_summary["rows_without_features"] == 2
        mismatch = [
            e for e in logs if e["event"] == "station_eval_no_features"
        ]
        assert [e["reason"] for e in mismatch] == [
            "postprocess_radar_ts_mismatch",
        ]
        assert mismatch[0]["radar_ts"] == RADAR_TS.isoformat()

    async def test_a_point_the_cycle_never_scored_is_named(
        self, config: Config, tmp_path: Path,
    ) -> None:
        """A station missing from the cycle's point list is reported, not hidden."""
        import structlog.testing

        from dmi_nowcast_sidecar.push.postprocess import CyclePostprocess

        full = _cycle_postprocess(_postprocess_table(tmp_path))
        # Home and 06180 only: 06120 asked for features the cycle never built.
        partial = CyclePostprocess(
            radar_ts_utc=full.radar_ts_utc,
            generated_at_utc=full.generated_at_utc,
            keys=full.keys[:2],
            rows=full.rows[:2],
            p_post={
                lead: values[:2] for lead, values in full.p_post.items()
            },
            fitted_at_utc=full.fitted_at_utc,
        )
        service = StationEvalService(
            config, _engine(_products(), postprocess=partial),
        )
        with structlog.testing.capture_logs() as logs:
            await service.after_cycle(_cycle_result())

        rows = {r["station_id"]: r for r in _read_partition(config)}
        assert rows["06180"]["raw_frac_30"] is not None
        assert rows["06120"]["raw_frac_30"] is None
        assert service.last_summary["rows_with_features"] == 1
        assert service.last_summary["rows_without_features"] == 1
        unserved = [
            e for e in logs if e["event"] == "station_eval_no_features"
        ]
        assert [e["reason"] for e in unserved] == ["point_not_scored"]
        assert unserved[0]["stations"] == 1
        assert unserved[0]["examples"] == ["06120"]
