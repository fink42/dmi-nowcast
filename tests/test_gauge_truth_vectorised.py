"""The vectorised gauge-truth load must equal the reference, exactly.

``warning_score.gauge_slot_amounts`` + ``warning_score.onsets`` are the
definition of a wet slot and of an onset. ``gauge_truth_vectorised`` is a
numpy rewrite of the loop that three consumers ran over them, and the
only thing that makes the rewrite safe is that it is checked against the
original on the cases that broke it: gaps in the reporting, DMI's trace
sentinel, two readings inside one slot, a slot straddling two month
partitions, a station that reports only the duration parameter.

The reference here is deliberately a *copy* of the loop the callers ran —
month by month, padded, unioning the onsets — rather than a call into one
of them, because the sidecar's copy of that loop is not importable from
this suite and the point is to pin the behaviour, not the caller.
"""
from __future__ import annotations

import os
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from dmi_nowcast_core.metobs import Observation
from dmi_nowcast_core.station_store import StationObsStore
from dmi_nowcast_core.warning_score import (
    DEFAULT_DRY_MIN,
    DEFAULT_GAUGE_PAD_MIN,
    DEFAULT_ONSET_MIN_MM,
    PRECIP_DUR_PARAM,
    PRECIP_PARAM,
    SILENT_GAUGE_SHARE,
    SILENT_MIN_KNOWN_SLOTS,
    SILENT_MIN_STATIONS,
    SLOT_MIN,
    gauge_slot_amounts,
    gauge_slots,
    gauge_truth_vectorised,
    onsets,
)

UTC = timezone.utc
PAD = timedelta(minutes=DEFAULT_GAUGE_PAD_MIN)


# ---------------------------------------------------------------------------
# The reference: what the three consumers did, month by month
# ---------------------------------------------------------------------------


def _months_between(start: datetime, end: datetime) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        out.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return out


def reference_truth(
    root: Path,
    stations: list[str],
    start: datetime,
    end: datetime,
    *,
    dry_min: int = DEFAULT_DRY_MIN,
    onset_min_mm: float = DEFAULT_ONSET_MIN_MM,
) -> tuple[dict[str, list[datetime]], dict[str, datetime], int, dict]:
    """``threshold_sweep.gauge_truth`` / ``quality_report._gauge_truth``.

    Onsets unioned over padded month windows, the last known slot per
    station, the known-slot tally (which double counts the pad overlaps,
    exactly as the shipped loops do), and every known slot's wet flag.
    """
    store = StationObsStore(root)
    onset_sets: dict[str, set[datetime]] = {}
    known_until: dict[str, datetime] = {}
    wet_at: dict[tuple[str, datetime], bool] = {}
    known_slots = 0
    for (year, month) in _months_between(start, end):
        month_start = datetime(year, month, 1, tzinfo=UTC) - PAD
        if month == 12:
            month_end = datetime(year + 1, 1, 1, tzinfo=UTC) + PAD
        else:
            month_end = datetime(year, month + 1, 1, tzinfo=UTC) + PAD
        table = store.read(
            month_start, month_end,
            [PRECIP_PARAM, PRECIP_DUR_PARAM], list(stations),
        )
        for station in stations:
            slots = gauge_slot_amounts(
                table, station, start_utc=month_start, end_utc=month_end,
            )
            if not slots:
                continue
            onset_sets.setdefault(station, set()).update(
                onsets(slots, dry_min, onset_min_mm=onset_min_mm),
            )
            for stamp, wet, _mm in slots:
                if wet is None:
                    continue
                known_slots += 1
                wet_at[(station, stamp)] = wet
                previous = known_until.get(station)
                if previous is None or stamp > previous:
                    known_until[station] = stamp
    return (
        {s: sorted(v) for s, v in onset_sets.items()},
        known_until,
        known_slots,
        wet_at,
    )


def assert_same(
    root, stations, start, end,
    *, dry_min=DEFAULT_DRY_MIN, onset_min_mm=DEFAULT_ONSET_MIN_MM,
):
    """Both implementations, every field compared."""
    want_onsets, want_known, want_slots, want_wet = reference_truth(
        root, stations, start, end,
        dry_min=dry_min, onset_min_mm=onset_min_mm,
    )
    truth = gauge_truth_vectorised(
        root, start, end, stations,
        dry_min=dry_min, onset_min_mm=onset_min_mm,
    )
    for station in stations:
        assert truth.onsets[station] == want_onsets.get(station, []), station
    assert truth.known_until == want_known
    assert truth.known_slots == want_slots
    for (station, stamp), wet in want_wet.items():
        assert truth.wet_at(station, stamp) is wet, (station, stamp)
    return truth


def write(root: Path, rows) -> None:
    StationObsStore(root).append(rows)


def obs(station, when, parameter=PRECIP_PARAM, value=0.0) -> Observation:
    return Observation(
        station_id=station, observed_utc=when,
        parameter_id=parameter, value=value,
    )


# ---------------------------------------------------------------------------
# Hand-made series
# ---------------------------------------------------------------------------

DAY = datetime(2026, 6, 10, 0, 0, tzinfo=UTC)


def _slot(n: int, base: datetime = DAY) -> datetime:
    return base + timedelta(minutes=SLOT_MIN * n)


def test_a_plain_dry_spell_then_rain_is_one_onset(tmp_path: Path) -> None:
    # Six dry slots and 0.4 mm: an onset under the shipped defaults, which
    # is what this case is pinned on.
    rows = [obs("06074", _slot(n), value=0.0) for n in range(6)]
    rows.append(obs("06074", _slot(6), value=0.4))
    write(tmp_path, rows)
    truth = assert_same(
        tmp_path, ["06074"], DAY, DAY + timedelta(hours=2),
    )
    assert truth.onsets["06074"] == [_slot(6)]


def test_rain_that_never_delivers_is_not_an_onset(tmp_path: Path) -> None:
    """The same shape, drizzling: 0.1 mm and then nothing more."""
    rows = [obs("06074", _slot(n), value=0.0) for n in range(6)]
    rows.append(obs("06074", _slot(6), value=0.1))
    rows.append(obs("06074", _slot(7), value=0.0))
    write(tmp_path, rows)
    truth = assert_same(tmp_path, ["06074"], DAY, DAY + timedelta(hours=2))
    assert truth.onsets["06074"] == []
    # …and it is the amount rule that dropped it, not the dry run.
    loose = assert_same(
        tmp_path, ["06074"], DAY, DAY + timedelta(hours=2), onset_min_mm=0.0,
    )
    assert loose.onsets["06074"] == [_slot(6)]


def test_an_unreported_slot_never_certifies_a_dry_spell(tmp_path: Path) -> None:
    # Slots 0,1 dry, slot 2 missing, slot 3 dry, slot 4 wet: only two known
    # dry slots stand behind the rain, so it is not an onset.
    rows = [obs("06074", _slot(n), value=0.0) for n in (0, 1, 3)]
    rows.append(obs("06074", _slot(4), value=1.0))
    write(tmp_path, rows)
    truth = assert_same(
        tmp_path, ["06074"], DAY, DAY + timedelta(hours=2), dry_min=30,
    )
    assert truth.onsets["06074"] == []


def test_the_trace_sentinel_is_below_the_threshold_not_a_negative_depth(
    tmp_path: Path,
) -> None:
    # DMI's "traces of precipitation" marker. It must read as 0.0 mm — dry
    # by the amount arm — and never subtract from the shower it belongs to.
    rows = [obs("06074", _slot(n), value=-0.1) for n in range(4)]
    rows.append(obs("06074", _slot(4), value=0.2))
    rows.append(obs("06074", _slot(5), value=0.3))
    write(tmp_path, rows)
    truth = assert_same(
        tmp_path, ["06074"], DAY, DAY + timedelta(hours=2), dry_min=30,
    )
    assert truth.onsets["06074"] == [_slot(4)]
    series = truth.series["06074"]
    assert series.wet_at(_slot(0)) is False
    assert [mm for _t, mm in series.onsets_with_amounts(30)] == [pytest.approx(0.5)]


def test_two_readings_in_one_slot_take_the_larger(tmp_path: Path) -> None:
    rows = [obs("06074", _slot(n), value=0.0) for n in range(4)]
    # 07:41 and 07:45 both belong to the slot ending 07:50.
    rows.append(obs("06074", _slot(4) - timedelta(minutes=9), value=0.0))
    rows.append(obs("06074", _slot(4) - timedelta(minutes=5), value=0.6))
    write(tmp_path, rows)
    truth = assert_same(
        tmp_path, ["06074"], DAY, DAY + timedelta(hours=2), dry_min=30,
    )
    assert truth.onsets["06074"] == [_slot(4)]


def test_the_duration_arm_alone_makes_a_slot_wet_and_known(
    tmp_path: Path,
) -> None:
    rows = [obs("06074", _slot(n), PRECIP_DUR_PARAM, 0.0) for n in range(4)]
    rows.append(obs("06074", _slot(4), PRECIP_DUR_PARAM, 2.0))
    write(tmp_path, rows)
    truth = assert_same(
        tmp_path, ["06074"], DAY, DAY + timedelta(hours=2),
        dry_min=30, onset_min_mm=0.0,
    )
    assert truth.onsets["06074"] == [_slot(4)]
    # No amount was ever reported, so the depth stays unknown — which the
    # amount test reads as zero millimetres, not as evidence of rain. Under
    # the shipped floor this wet slot is therefore not an onset at all.
    series = truth.series["06074"]
    assert series.onsets_with_amounts(30, onset_min_mm=0.2) == []


def test_a_slot_end_exactly_on_the_boundary_stays_in_its_own_slot(
    tmp_path: Path,
) -> None:
    # 07:20:00 IS the end of (07:10, 07:20]; 07:20:01 opens the next one.
    rows = [obs("06074", _slot(n), value=0.0) for n in range(4)]
    rows.append(obs("06074", _slot(4), value=0.9))
    rows.append(obs("06074", _slot(4) + timedelta(seconds=1), value=0.0))
    write(tmp_path, rows)
    truth = assert_same(
        tmp_path, ["06074"], DAY, DAY + timedelta(hours=2), dry_min=30,
    )
    assert truth.onsets["06074"] == [_slot(4)]


def test_an_onset_across_a_month_boundary_is_found_once(tmp_path: Path) -> None:
    # The dry spell is in June's partition, the rain in July's, and the
    # month-by-month reader only sees both because of the pad. The
    # vectorised grid spans them, and the two must agree.
    boundary = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    rows = [
        obs("06074", boundary - timedelta(minutes=SLOT_MIN * n), value=0.0)
        for n in (1, 2, 3, 4)
    ]
    rows.append(obs("06074", boundary, value=0.0))
    rows.append(obs("06074", boundary + timedelta(minutes=SLOT_MIN), value=0.7))
    write(tmp_path, rows)
    truth = assert_same(
        tmp_path, ["06074"],
        boundary - timedelta(days=1), boundary + timedelta(days=1),
        dry_min=30,
    )
    assert truth.onsets["06074"] == [boundary + timedelta(minutes=SLOT_MIN)]


def test_several_stations_never_borrow_each_others_slots(
    tmp_path: Path,
) -> None:
    rows = []
    for n in range(4):
        rows.append(obs("06074", _slot(n), value=0.0))
        rows.append(obs("06079", _slot(n), value=5.0))
    rows.append(obs("06074", _slot(4), value=1.0))
    write(tmp_path, rows)
    truth = assert_same(
        tmp_path, ["06074", "06079"], DAY, DAY + timedelta(hours=2),
        dry_min=30,
    )
    assert truth.onsets["06074"] == [_slot(4)]
    # 06079 rained through the whole record: no dry spell, no onset.
    assert truth.onsets["06079"] == []


def test_a_station_the_archive_never_heard_of_scores_nothing(
    tmp_path: Path,
) -> None:
    write(tmp_path, [obs("06074", _slot(n), value=0.0) for n in range(4)])
    truth = assert_same(
        tmp_path, ["06074", "99999"], DAY, DAY + timedelta(hours=2),
    )
    # An entry, so a caller can iterate stations without a KeyError…
    assert truth.onsets["99999"] == []
    # …but no ``known_until``, which is the test the callers use to leave a
    # station out of the scored pool entirely.
    assert "99999" not in truth.known_until


def test_a_missing_partition_is_not_an_error(tmp_path: Path) -> None:
    truth = gauge_truth_vectorised(
        tmp_path, DAY, DAY + timedelta(days=1), ["06074"],
    )
    assert truth.onsets == {"06074": []}
    assert truth.known_until == {}
    assert truth.known_slots == 0


@pytest.mark.parametrize("onset_min_mm", [0.0, 0.2, 0.5])
@pytest.mark.parametrize("dry_min", [10, 30, 60, 120])
def test_every_dry_spell_length_matches_the_reference(
    tmp_path: Path, dry_min: int, onset_min_mm: float,
) -> None:
    rng = random.Random(4 + dry_min)
    rows = []
    for n in range(0, 24 * 6 * 3):
        roll = rng.random()
        if roll < 0.04:
            continue  # the station said nothing about this slot
        # Mostly dry, as Denmark is: a two-hour dry spell has to be
        # reachable or the longest variant would have nothing to find.
        value = 0.0 if roll < 0.93 else round(rng.uniform(0.0, 4.0), 1)
        rows.append(obs("06074", _slot(n), value=value))
        if rng.random() < 0.5:
            # The duration arm follows the amount, apart from the odd
            # drizzle that rounds to 0.0 mm and still wets a road.
            minutes = (
                float(rng.randint(1, 10)) if value >= 0.1
                else (1.0 if rng.random() < 0.05 else 0.0)
            )
            rows.append(obs("06074", _slot(n), PRECIP_DUR_PARAM, minutes))
    write(tmp_path, rows)
    truth = assert_same(
        tmp_path, ["06074"], DAY, DAY + timedelta(days=3),
        dry_min=dry_min, onset_min_mm=onset_min_mm,
    )
    assert truth.onsets["06074"], "the fixture should produce some onsets"


def test_a_random_month_of_several_stations_matches_the_reference(
    tmp_path: Path,
) -> None:
    """The whole shape at once: gaps, traces, duplicates, both arms."""
    rng = random.Random(11)
    stations = ["06074", "06079", "06081"]
    base = datetime(2026, 5, 28, tzinfo=UTC)
    rows = []
    for station in stations:
        for n in range(0, 6 * 24 * 8):
            when = base + timedelta(minutes=SLOT_MIN * n)
            roll = rng.random()
            if roll < 0.15:
                continue
            if roll < 0.2:
                value = -0.1  # trace
            elif roll < 0.75:
                value = 0.0
            else:
                value = round(rng.uniform(0.0, 6.0), 1)
            # Half the readings land off the slot end, which is where the
            # ceiling in ``slot_end_of`` earns its keep.
            offset = timedelta(seconds=rng.choice([0, -61, -299, -1]))
            rows.append(obs(station, when + offset, value=value))
            if rng.random() < 0.4:
                rows.append(obs(
                    station, when, PRECIP_DUR_PARAM,
                    float(rng.choice([0, 0, 1, 4, 10])),
                ))
    write(tmp_path, rows)
    truth = assert_same(
        tmp_path, stations, base, base + timedelta(days=8),
    )
    strict = sum(len(v) for v in truth.onsets.values())
    assert strict > 5, "the fixture should produce onsets under the shipped rule"
    # The same archive under the rule that shipped before the amount test:
    # strictly more onsets, and the two implementations agree on both.
    loose = assert_same(
        tmp_path, stations, base, base + timedelta(days=8),
        dry_min=30, onset_min_mm=0.0,
    )
    assert sum(len(v) for v in loose.onsets.values()) > strict


def test_an_alternative_onset_definition_costs_no_second_read(
    tmp_path: Path,
) -> None:
    """``onsets_for`` re-derives from the grid already in memory.

    The variant analysis (``scripts/onset_sensitivity.py``) asks five
    questions of one archive read; each must give what a fresh load under
    those parameters gives.
    """
    rng = random.Random(7)
    rows = []
    for n in range(6 * 24 * 4):
        roll = rng.random()
        if roll < 0.1:
            continue
        rows.append(obs(
            "06074", _slot(n),
            value=0.0 if roll < 0.72 else round(rng.uniform(0.0, 3.0), 1),
        ))
    write(tmp_path, rows)
    start, end = DAY, DAY + timedelta(days=4)
    truth = gauge_truth_vectorised(tmp_path, start, end, ["06074"])
    for dry_min in (30, 60, 120):
        for floor in (None, 0.2, 0.5):
            fresh = gauge_truth_vectorised(
                tmp_path, start, end, ["06074"],
                dry_min=dry_min, onset_min_mm=floor,
            )
            again = truth.onsets_for(dry_min, onset_min_mm=floor)
            assert [t for t, _mm in again["06074"]] == fresh.onsets["06074"]


def test_the_amount_test_spans_the_onset_slot_and_the_next(
    tmp_path: Path,
) -> None:
    rows = [obs("06074", _slot(n), value=0.0) for n in range(4)]
    rows.append(obs("06074", _slot(4), value=0.1))
    rows.append(obs("06074", _slot(5), value=0.3))
    write(tmp_path, rows)
    truth = gauge_truth_vectorised(tmp_path, DAY, DAY + timedelta(hours=2), ["06074"])
    series = truth.series["06074"]
    assert [t for t, _mm in series.onsets_with_amounts(30)] == [_slot(4)]
    assert series.onsets_with_amounts(30, onset_min_mm=0.4) != []
    assert series.onsets_with_amounts(30, onset_min_mm=0.5) == []


def test_a_failed_amount_test_still_resets_the_dry_run(tmp_path: Path) -> None:
    """It rained; the slot after it is not the start of a new event."""
    rows = [obs("06074", _slot(n), value=0.0) for n in range(4)]
    rows.append(obs("06074", _slot(4), value=0.1))   # wet, but only 0.1 mm
    rows.append(obs("06074", _slot(5), value=2.0))   # rain in earnest
    write(tmp_path, rows)
    truth = gauge_truth_vectorised(tmp_path, DAY, DAY + timedelta(hours=2), ["06074"])
    series = truth.series["06074"]
    # Without the amount test the first slot is the onset; with a floor it
    # cannot reach, the candidate is dropped AND the second slot is not
    # promoted, because the dry run behind it is zero.
    assert [t for t, _mm in series.onsets_with_amounts(30, onset_min_mm=0.0)] == [
        _slot(4),
    ]
    assert series.onsets_with_amounts(30, onset_min_mm=2.5) == []


def test_the_slot_list_matches_the_reference_grid(tmp_path: Path) -> None:
    rows = [obs("06074", _slot(n), value=float(n % 3)) for n in range(6)]
    write(tmp_path, rows)
    start, end = DAY, DAY + timedelta(hours=1)
    truth = gauge_truth_vectorised(tmp_path, start, end, ["06074"])
    series = truth.series["06074"]
    store = StationObsStore(tmp_path)
    month_start = datetime(2026, 6, 1, tzinfo=UTC) - PAD
    month_end = datetime(2026, 7, 1, tzinfo=UTC) + PAD
    table = store.read(
        month_start, month_end, [PRECIP_PARAM, PRECIP_DUR_PARAM], ["06074"],
    )
    want = gauge_slots(table, "06074", start_utc=month_start, end_utc=month_end)
    assert series.slots() == want


# ---------------------------------------------------------------------------
# The real archive, when this machine has one
# ---------------------------------------------------------------------------

#: A corpus root with ``stations/obs/YYYY/MM.parquet`` under it. Set it to
#: run the equality and benchmark checks against real DMI observations;
#: CI has no archive and skips them.
LOCAL_CORPUS = os.environ.get("DMI_NOWCAST_TEST_CORPUS")


def _local_month() -> tuple[Path, int, int]:
    if not LOCAL_CORPUS:
        pytest.skip("set DMI_NOWCAST_TEST_CORPUS to a corpus root to run this")
    root = Path(LOCAL_CORPUS)
    # Month files and (since review R5) day files alike.
    store = StationObsStore(root)
    months = sorted({
        (span[0].year, span[0].month)
        for span in map(store.partition_span, store.partitions()) if span
    })
    if not months:
        pytest.skip(f"no station observations under {root}")
    year, month = months[-1]
    return root, year, month


@pytest.mark.slow
def test_a_real_month_matches_the_reference() -> None:
    """The same equality, on rows DMI actually published.

    Skipped without a local archive. It is the check that matters most —
    the hand-made series cannot reproduce what a hundred real stations do
    with late reports, duplicated instants and parameters that come and
    go — and it is far too slow for CI, because the reference side is the
    half-hour loop this whole change exists to remove.
    """
    root, year, month = _local_month()
    stations = StationObsStore(root).station_ids_in_month(year, month)[:12]
    start = datetime(year, month, 1, tzinfo=UTC)
    assert_same(root, stations, start, start + timedelta(days=1))


# ---------------------------------------------------------------------------
# Silent station-months
# ---------------------------------------------------------------------------
#
# Twelve stations over 2026-06-21 .. 2026-08-10, so June and August carry
# 1 440 known slots each and July all 4 464. A normal station has two wet
# slots a day (0.3 mm each), a wet share of 2/144. In July:
#
#   S00  silent: not one wet slot, but normal in June and August, with
#        rain planted right around the seams of the silent month
#   S01  12 wet slots, just UNDER 0.2 x the median (62 x 0.2 = 12.4)
#   S02  13 wet slots, just over it

SILENT_START = datetime(2026, 6, 21, tzinfo=UTC)
SILENT_END = datetime(2026, 8, 11, tzinfo=UTC)
JULY = datetime(2026, 7, 1, tzinfo=UTC)
AUGUST = datetime(2026, 8, 1, tzinfo=UTC)
SILENT_STATIONS = [f"S{n:02d}" for n in range(12)]
MINUTE = timedelta(minutes=1)


def _silent_value(station: str, when: datetime) -> float:
    day_slot = when.hour * 6 + when.minute // 10
    in_july = JULY <= when < AUGUST
    if station == "S00":
        # Rain in the last slot of June, 30 min into August, and again
        # after a proper dry spell of August's own.
        if when in (JULY - 10 * MINUTE, AUGUST + 30 * MINUTE,
                    AUGUST + 120 * MINUTE):
            return 0.4
        if in_july:
            return 0.0
    if in_july and station in ("S01", "S02"):
        wet_days = 12 if station == "S01" else 13
        return 0.3 if day_slot == 60 and when.day <= wet_days else 0.0
    return 0.3 if day_slot in (60, 61) else 0.0


def _silent_rows(value=_silent_value, stations=SILENT_STATIONS):
    n = int((SILENT_END - SILENT_START) / timedelta(minutes=SLOT_MIN))
    stamps = [SILENT_START + timedelta(minutes=SLOT_MIN * k) for k in range(n)]
    return [
        obs(station, when, value=value(station, when))
        for station in stations for when in stamps
    ]


@pytest.fixture(scope="module")
def silent_store(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("silent")
    write(root, _silent_rows())
    return root


def _silent_truth(root: Path, share: float, stations=SILENT_STATIONS, **kwargs):
    return gauge_truth_vectorised(
        root, SILENT_START, SILENT_END, stations, silent_share=share, **kwargs,
    )


def _identical(a, b) -> bool:
    import numpy as np

    return (
        a.onsets == b.onsets
        and a.known_until == b.known_until
        and a.known_slots == b.known_slots
        and a.silent_months == b.silent_months
        and list(a.series) == list(b.series)
        and all(
            np.array_equal(
                getattr(a.series[s], name), getattr(b.series[s], name),
                equal_nan=name in ("mm", "dur"),
            )
            for s in a.series
            for name in ("slot_end", "mm", "dur", "known", "wet")
        )
    )


def test_the_silent_rule_is_off_by_default(silent_store: Path) -> None:
    truth = gauge_truth_vectorised(
        silent_store, SILENT_START, SILENT_END, SILENT_STATIONS,
    )
    assert truth.silent_months == ()
    # The silent station against the reference loop, which has no such rule.
    alone = assert_same(silent_store, ["S00"], SILENT_START, SILENT_END)
    assert alone.onsets["S00"] == truth.onsets["S00"]
    assert _identical(truth, _silent_truth(silent_store, 0.0))
    assert truth.wet_at("S00", datetime(2026, 7, 15, tzinfo=UTC)) is False


def test_only_the_silent_month_is_masked(silent_store: Path) -> None:
    off = _silent_truth(silent_store, 0.0)
    lines: list[str] = []
    on = _silent_truth(silent_store, SILENT_GAUGE_SHARE, log=lines.append)

    assert [(r.station_id, r.month, r.known_slots, r.wet_slots)
            for r in on.silent_months] == [
        ("S00", "2026-07", 4464, 0),
        # Some rain, but under the share. S02 has one wet slot more.
        ("S01", "2026-07", 4464, 12),
    ]
    assert on.silent_months[0].median_wet_share == pytest.approx(2 / 144)
    assert [line for line in lines if line.startswith("silent gauge")] == [
        "silent gauge S00 2026-07: 4464 known slot(s), wet share 0.00% "
        "against a median of 1.39% — masked as unknown",
        "silent gauge S01 2026-07: 4464 known slot(s), wet share 0.27% "
        "against a median of 1.39% — masked as unknown",
    ]
    for station in ("S00", "S01"):
        for when, wet in on.series[station].slots():
            if JULY <= when < AUGUST:
                assert wet is None, (station, when)
            else:
                assert wet is off.wet_at(station, when), (station, when)
        # Unknown everywhere it is read: no depth survives the mask either.
        masked = ~on.series[station].known
        assert (on.series[station].mm[masked] != on.series[station].mm[masked]).all()
        assert not on.series[station].known_grid().all_known(
            JULY + 60 * MINUTE, JULY + 90 * MINUTE,
        )
        # The good month before it keeps every onset it had.
        june = [t for t in off.onsets[station] if t < JULY]
        assert june and [t for t in on.onsets[station] if t < JULY] == june
        assert not [t for t in on.onsets[station] if JULY <= t < AUGUST]
    for station in SILENT_STATIONS[2:]:
        assert on.onsets[station] == off.onsets[station]
        assert on.known_until[station] == off.known_until[station]
    assert on.known_slots < off.known_slots


def test_a_masked_month_resets_the_dry_run_behind_it(silent_store: Path) -> None:
    """August's first hour has no dry evidence of its own to stand on."""
    off = _silent_truth(silent_store, 0.0)
    on = _silent_truth(silent_store, SILENT_GAUGE_SHARE)
    early, later = AUGUST + 30 * MINUTE, AUGUST + 120 * MINUTE
    assert early in off.onsets["S00"] and later in off.onsets["S00"]
    assert early not in on.onsets["S00"]
    assert later in on.onsets["S00"]


def test_a_silent_last_month_ends_the_known_record(tmp_path: Path) -> None:
    """``known_until`` falls back to the last slot worth believing."""
    write(tmp_path, [
        row for row in _silent_rows()
        if not (row.station_id == "S00" and row.observed_utc >= AUGUST)
    ])
    truth = _silent_truth(tmp_path, SILENT_GAUGE_SHARE)
    assert truth.known_until["S00"] == JULY - 10 * MINUTE


def test_the_silent_rule_agrees_with_a_row_at_a_time_reference(
    silent_store: Path,
) -> None:
    """The definition in plain Python over the reference slot reader."""
    from statistics import median

    first, last = SILENT_START.replace(day=1) - PAD, datetime(2026, 9, 1, tzinfo=UTC) + PAD
    table = StationObsStore(silent_store).read(
        first, last, [PRECIP_PARAM, PRECIP_DUR_PARAM], SILENT_STATIONS,
    ).to_pylist()
    by_station: dict[str, list] = {s: [] for s in SILENT_STATIONS}
    for row in table:
        by_station[row["station_id"]].append(row)
    slots = {
        s: gauge_slot_amounts(by_station[s], s, start_utc=first, end_utc=last)
        for s in SILENT_STATIONS
    }
    silent = set()
    for month in (5, 6, 7, 8, 9):
        shares = {}
        for station, rows in slots.items():
            flags = [w for t, w, _mm in rows if t.month == month and w is not None]
            if len(flags) >= SILENT_MIN_KNOWN_SLOTS:
                shares[station] = sum(flags) / len(flags)
        if len(shares) >= SILENT_MIN_STATIONS and median(shares.values()) > 0:
            floor = SILENT_GAUGE_SHARE * median(shares.values())
            silent |= {(s, month) for s, share in shares.items() if share < floor}
    assert silent == {("S00", 7), ("S01", 7)}

    truth = _silent_truth(silent_store, SILENT_GAUGE_SHARE)
    for station, rows in slots.items():
        want = [
            (t, None, None) if (station, t.month) in silent else (t, wet, mm)
            for t, wet, mm in rows
        ]
        assert truth.onsets[station] == onsets(want), station
        assert truth.series[station].slots() == [(t, w) for t, w, _mm in want]
        assert truth.known_until[station] == max(
            t for t, w, _mm in want if w is not None
        )


def test_a_dry_month_masks_nobody(tmp_path: Path) -> None:
    """One wet station cannot convict eleven dry ones: the median is 0."""
    write(tmp_path, _silent_rows(
        lambda station, when: _silent_value(station, when) if station == "S05" else 0.0,
    ))
    assert _silent_truth(tmp_path, SILENT_GAUGE_SHARE).silent_months == ()


def test_too_few_stations_or_slots_mask_nobody(silent_store: Path) -> None:
    # Ten stations are enough, nine are not.
    ten = _silent_truth(silent_store, SILENT_GAUGE_SHARE, SILENT_STATIONS[:10])
    assert {r.station_id for r in ten.silent_months} == {"S00", "S01"}
    nine = _silent_truth(silent_store, SILENT_GAUGE_SHARE, SILENT_STATIONS[:9])
    assert nine.silent_months == ()


def test_a_station_month_under_the_slot_floor_is_not_judged(tmp_path: Path) -> None:
    """Silence for part of a month is not enough evidence on its own."""
    rows = _silent_rows()
    cut = JULY + (SILENT_MIN_KNOWN_SLOTS - 1) * SLOT_MIN * MINUTE
    write(tmp_path, [
        row for row in rows
        if not (row.station_id == "S00" and cut <= row.observed_utc < AUGUST)
    ])
    truth = _silent_truth(tmp_path, SILENT_GAUGE_SHARE)
    assert [r.station_id for r in truth.silent_months] == ["S01"]


def test_the_mask_does_not_acquit_a_dead_gauge(tmp_path: Path) -> None:
    """06080: silent in every month AND never wet. Masking its months takes
    away the slots the dead-gauge rule counts, so they are counted back."""
    from dmi_nowcast_core.warning_score import dead_gauge_scan

    write(tmp_path, _silent_rows(
        lambda station, when: 0.0 if station == "S03" else _silent_value(station, when),
    ))
    off = _silent_truth(tmp_path, 0.0)
    on = _silent_truth(tmp_path, SILENT_GAUGE_SHARE)
    assert [r.month for r in on.silent_months if r.station_id == "S03"] == [
        "2026-06", "2026-07", "2026-08",
    ]
    assert not on.series["S03"].known.any()
    [row] = dead_gauge_scan(on)
    assert row.station_id == "S03"
    # The same verdict on the same evidence, mask or no mask.
    assert dead_gauge_scan(off) == [row]


@pytest.mark.parametrize("share", [-0.1, 1.0, float("nan")])
def test_a_share_outside_the_unit_interval_is_refused(
    tmp_path: Path, share: float,
) -> None:
    with pytest.raises(ValueError, match="silent-gauge share"):
        _silent_truth(tmp_path, share)


@pytest.mark.slow
def test_the_whole_local_corpus_loads_in_seconds() -> None:
    """The budget, measured: the full archive in well under a minute.

    The number this pins is not a micro-benchmark, it is the reason the
    nightly report was killed on the VM — the row-at-a-time load took
    about half an hour and 5.5 GB for what is here a few seconds and a
    few tens of megabytes. Skipped without a local archive.
    """
    import resource
    import time

    if not LOCAL_CORPUS:
        pytest.skip("set DMI_NOWCAST_TEST_CORPUS to a corpus root to run this")
    root = Path(LOCAL_CORPUS)
    store = StationObsStore(root)
    months = sorted({
        (span[0].year, span[0].month)
        for span in map(store.partition_span, store.partitions()) if span
    })
    if len(months) < 2:
        pytest.skip("need at least two months of observations to be worth timing")
    (first_y, first_m), (last_y, last_m) = months[0], months[-1]
    start = datetime(first_y, first_m, 1, tzinfo=UTC)
    end = datetime(last_y, last_m, 28, tzinfo=UTC)

    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    started = time.perf_counter()
    truth = gauge_truth_vectorised(root, start, end, None)
    elapsed = time.perf_counter() - started
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1 if os.uname().sysname == "Darwin" else 1024  # ru_maxrss units
    grew = (peak - before) * scale / (1024 * 1024)
    print(
        f"\n{len(truth.series)} station(s), {truth.known_slots} known slot(s), "
        f"{sum(len(v) for v in truth.onsets.values())} onset(s) "
        f"in {elapsed:.1f}s, RSS +{grew:.0f} MB"
    )
    assert elapsed < 60.0
    assert grew < 500.0
