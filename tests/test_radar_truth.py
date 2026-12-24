"""The radar definition of rain at a place and of a rain start."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from dmi_nowcast_core.radar_truth import (
    RADAR_FRAME_MIN,
    radar_series,
    rain_at_points,
    truth_header,
)
from dmi_nowcast_core.warning_score import score_warnings

T0 = datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc)
E0 = int(T0.timestamp())


def _reference(rain, rows, cols, radius_px=2.0, min_valid=0.5):
    """The definition written the slow way, one point at a time."""
    out = []
    for r, c in zip(rows, cols):
        values, n = [], 0
        for i in range(int(np.floor(r)) - 4, int(np.floor(r)) + 5):
            for j in range(int(np.floor(c)) - 4, int(np.floor(c)) + 5):
                if (i + 0.5 - r) ** 2 + (j + 0.5 - c) ** 2 > radius_px**2 + 1e-9:
                    continue
                n += 1
                if 0 <= i < rain.shape[0] and 0 <= j < rain.shape[1]:
                    if np.isfinite(rain[i, j]):
                        values.append(float(rain[i, j]))
        enough = values and len(values) >= n * min_valid
        out.append(np.percentile(values, 90) if enough else np.nan)
    return np.array(out)


def test_rain_at_points_equals_the_definition_everywhere():
    rng = np.random.default_rng(1)
    rain = rng.gamma(1.2, 2.0, size=(40, 50)).astype(np.float32)
    rain[rng.random(rain.shape) < 0.4] = np.nan
    rows = np.concatenate([rng.uniform(-3, 43, 400), [8.0, 8.5, 0.0, 40.0]])
    cols = np.concatenate([rng.uniform(-3, 53, 400), [12.0, 12.5, 0.0, 50.0]])
    got = rain_at_points(rain, rows, cols, pixel_km=0.5)
    want = _reference(rain, rows, cols)
    assert got.dtype == np.float64
    assert np.isnan(want).any() and np.isfinite(want).any()
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)


def test_the_disc_is_centred_on_the_point_not_beside_it():
    """A pixel index is an EDGE: the 12 pixels around (8, 8) are symmetric."""
    rng = np.random.default_rng(2)
    field = rng.uniform(1.0, 9.0, size=(16, 16))
    at = lambda z: rain_at_points(z, [8.0], [8.0], pixel_km=0.5)[0]  # noqa: E731
    assert at(field) == at(field[::-1]) == at(field[:, ::-1]) == at(field.T)
    # Which pixels are read. Two 9s of twelve values interpolate below 9;
    # a third one inside the disc lifts the percentile to 9.
    fixed = {(7, 7), (8, 8)}
    read = set(fixed)
    for i in range(16):
        for j in range(16):
            z = np.full((16, 16), 5.0)
            for hot in fixed | {(i, j)}:
                z[hot] = 9.0
            if at(z) == 9.0:
                read.add((i, j))
    square = {(i, j) for i in range(6, 10) for j in range(6, 10)}
    assert read == square - {(6, 6), (6, 9), (9, 6), (9, 9)}


def test_half_of_the_disc_must_be_valid():
    rain = np.full((16, 16), np.nan, np.float32)
    rain[6:10, 6:8] = 2.0                      # left half of the 12 pixels
    assert rain_at_points(rain, [8.0], [8.0], pixel_km=0.5)[0] == 2.0
    rain[6, 7] = np.nan
    assert np.isnan(rain_at_points(rain, [8.0], [8.0], pixel_km=0.5)[0])


def test_points_off_the_grid_and_bad_input():
    rain = np.ones((8, 8), np.float32)
    got = rain_at_points(
        rain, [np.nan, -1e18, 4.0, 1e6], [4.0, 4.0, 4.0, 4.0], pixel_km=0.5,
    )
    np.testing.assert_array_equal(got, [np.nan, np.nan, 1.0, np.nan])
    with pytest.raises(ValueError, match="2-D"):
        rain_at_points(np.ones(4), [0.0], [0.0], pixel_km=0.5)
    with pytest.raises(ValueError, match="pixel_km"):
        rain_at_points(rain, [0.0], [0.0], pixel_km=0.0)


def _series(values, station="a", first=E0):
    stamps = first + 600 * np.arange(len(values))
    return radar_series([station] * len(values), stamps, values)


def test_first_finite_value_wins_and_times_are_rounded():
    s = radar_series(
        ["a", "a", "a", "b"],
        [E0 + 20, E0 - 30, E0 + 600, E0 + 1800],
        [np.nan, 0.7, 0.1, 3.0],
    )
    assert s.station_ids == ("a", "b") and s.first_sec == E0
    np.testing.assert_array_equal(s.rain[0], [0.7, 0.1, np.nan, np.nan])
    s = radar_series(["a", "a"], [E0, E0], [0.2, 9.0])
    assert s.rain[0, 0] == 0.2


def test_wet_window_is_open_at_t_and_closed_at_the_lead():
    s = _series([0.9, 0.0, 0.0, 0.5, 0.0])
    # Wet at t itself does not count; wet at exactly t + 30 does.
    y, ok = s.wet_outcome([0, 0], [E0, E0], 20)
    assert not y.any() and ok.all()
    y, ok = s.wet_outcome([0], [E0], 30)
    assert y[0] == 1.0 and ok[0]
    # Between two frames.
    y, ok = s.wet_outcome([0], [E0 + 180], 20)
    assert y[0] == 0.0 and ok[0]


def test_unknown_frames_make_a_dry_window_unusable_but_not_a_wet_one():
    s = _series([0.0, np.nan, 0.0, 2.0, 0.0])
    y, ok = s.wet_outcome([0], [E0], 20)
    assert y[0] == 0.0 and not ok[0]
    y, ok = s.wet_outcome([0], [E0], 30)
    assert y[0] == 1.0 and ok[0]
    # Off the end of the series, and before its beginning.
    assert not s.wet_outcome([0], [E0 + 2400], 20)[1][0]
    assert not s.wet_outcome([0], [E0 - 1800], 20)[1][0]
    # A station nobody has.
    assert s.station_index(["a", "zz"]).tolist() == [0, -1]
    assert not s.wet_outcome([-1], [E0], 30)[1][0]


def test_a_start_needs_six_known_dry_frames():
    dry6 = [0.0] * 6
    assert _series(dry6 + [0.5]).onsets() == {"a": [T0 + timedelta(minutes=60)]}
    assert _series([0.0] * 5 + [0.5]).onsets() == {"a": []}
    assert _series([0.0, 0.0, np.nan, 0.0, 0.0, 0.0, 0.5]).onsets() == {"a": []}
    # 0.4 mm/h is dry; the second wet frame is not a new start.
    assert _series([0.4] * 6 + [0.5, 3.0]).onsets() == {
        "a": [T0 + timedelta(minutes=60)]
    }


def test_start_window_reaches_ten_minutes_past_the_lead():
    s = _series([0.0] * 10 + [1.0] + [0.0] * 4)      # start at t0 + 100
    at = lambda m: [E0 + 60 * m]                     # noqa: E731
    assert s.start_outcome([0], at(70), 20)[0][0] == 1.0       # (70, 100]
    y, ok = s.start_outcome([0], at(60), 20)                   # (60, 90]
    assert y[0] == 0.0 and ok[0]
    # Started already: not in (100, 130], and the six before are known.
    y, ok = s.start_outcome([0], at(100), 20)
    assert y[0] == 0.0 and ok[0]


def test_start_window_needs_the_six_frames_before_it():
    s = _series([0.0] * 12)
    assert s.start_outcome([0], [E0 + 3000], 10)[1][0]         # frames 6-7
    assert not s.start_outcome([0], [E0 + 2400], 10)[1][0]     # frame 5
    values = [0.0] * 14
    values[3] = np.nan
    s = _series(values)
    # Frames 4..9 have the hole among their six; 10 and later do not.
    assert not s.start_outcome([0], [E0 + 600 * 8], 10)[1][0]
    assert s.start_outcome([0], [E0 + 600 * 9], 10)[1][0]


def test_dry_before_is_the_hour_up_to_and_including_t():
    s = _series([1.0] + [0.0] * 6 + [np.nan] + [0.0] * 7)
    dry = s.dry_before([0] * 15, E0 + 600 * np.arange(15))
    assert np.flatnonzero(dry).tolist() == [6, 13, 14]
    assert not s.dry_before([-1], [E0 + 3600])[0]


def test_outcomes_equal_a_row_at_a_time_reading():
    rng = np.random.default_rng(3)
    n = 400
    rain = np.where(rng.random((3, n)) < 0.12, 1.0, 0.0)
    rain[rng.random((3, n)) < 0.03] = np.nan
    ids = np.repeat(["a", "b", "c"], n)
    s = radar_series(ids, np.tile(E0 + 600 * np.arange(n), 3), rain.ravel())
    idx = rng.integers(0, 3, 500)
    t = E0 + rng.integers(-3600, 600 * n + 3600, 500)

    def frame(i, k):
        return rain[i, k] if 0 <= k < n else np.nan

    for lead in (10, 20, 30, 45, 60):
        wet_y, wet_ok = s.wet_outcome(idx, t, lead)
        on_y, on_ok = s.start_outcome(idx, t, lead)
        for q in range(500):
            i = idx[q]
            ks = [k for k in range(-20, n + 20)
                  if t[q] < E0 + 600 * k <= t[q] + 60 * lead]
            v = np.array([frame(i, k) for k in ks])
            assert wet_y[q] == float((v >= 0.5).any())
            assert wet_ok[q] == ((v >= 0.5).any() or np.isfinite(v).all())
            ks = [k for k in range(-20, n + 20)
                  if t[q] < E0 + 600 * k <= t[q] + 60 * (lead + 10)]
            start = any(
                frame(i, k) >= 0.5
                and all(frame(i, k - b) < 0.5 for b in range(1, 7)) for k in ks
            )
            need = [frame(i, k) for k in range(ks[0] - 6, ks[-1] + 1)]
            assert on_y[q] == float(start)
            assert on_ok[q] == (start or np.isfinite(need).all())


def test_known_grids_grade_a_warning_the_way_the_outcome_does():
    values = [0.0] * 20
    values[4] = np.nan
    s = _series(values)
    for k in range(6, 14):
        at = T0 + timedelta(minutes=10 * k)
        graded = score_warnings(
            [(at, 15.0)], [], lead_min=20, tolerance_min=RADAR_FRAME_MIN,
            gauge_known=s.known_grids()["a"],
        ).warnings[0].outcome
        usable = s.start_outcome([0], [at.timestamp()], 20)[1][0]
        assert (graded == "false_alarm") == bool(usable)
    assert s.known_until() == {"a": T0 + timedelta(minutes=190)}


def test_truth_header_states_the_definition():
    assert truth_header() == {
        "kind": "radar", "wet_mm_h": 0.5, "radius_km": 1.0, "dry_min": 60,
        "tolerance_min": 10,
    }
