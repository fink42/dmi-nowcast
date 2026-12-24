"""Rain at a place, and when it started, read from the radar itself.

One definition with many callers: the outcome the models are fitted on,
the limits, the served "raining now" reading, the replay and the quality
report. They must agree, so the numbers and the arithmetic live here.

**Rain at a place** is the 90th percentile of the rain rate over the radar
pixels whose CENTRE lies within :data:`RADAR_RADIUS_KM` of it
(:func:`rain_at_points`). At DMI's 500 m that is 11 to 14 pixels. It is wet
at :data:`RADAR_WET_MM_H` or more.

**A rain start** is a wet frame whose :data:`RADAR_DRY_MIN` minutes before
are all known and dry — six frames at one frame per
:data:`RADAR_FRAME_MIN` minutes. There is no amount rule.

**A missing frame is unknown, never dry.** It cannot certify a dry spell,
and a window that saw no rain but has a hole in it is not usable.

What this truth is not: DMI's composite is column-max reflectivity, so it
says what the radar saw aloft over the place, not what a rain gauge
collected on the ground.

Pure numpy: importable without Arrow, pyproj or the sidecar.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np

#: At or above this rate a frame is wet. The served "raining now" cut.
RADAR_WET_MM_H = 0.5

#: The disc a place is read over.
RADAR_RADIUS_KM = 1.0

#: Known dry minutes before a wet frame counts as a start.
RADAR_DRY_MIN = 60

#: DMI publishes one composite every ten minutes.
RADAR_FRAME_MIN = 10

#: A start may come this much later than the lead and still count: the
#: radar only looks once per frame.
RADAR_START_TOLERANCE_MIN = 10

#: Share of the disc's pixels that must be valid for the place to be read.
RADAR_MIN_VALID = 0.5

_FRAME_SEC = RADAR_FRAME_MIN * 60
_DRY_FRAMES = RADAR_DRY_MIN // RADAR_FRAME_MIN


def truth_header() -> dict[str, Any]:
    """The ``truth`` block a model fitted on this definition carries."""
    return {
        "kind": "radar",
        "wet_mm_h": RADAR_WET_MM_H,
        "radius_km": RADAR_RADIUS_KM,
        "dry_min": RADAR_DRY_MIN,
        "tolerance_min": RADAR_START_TOLERANCE_MIN,
    }


# ---------------------------------------------------------------------------
# Rain at a place
# ---------------------------------------------------------------------------


def p90_of_valid(values: np.ndarray, needed: Any) -> np.ndarray:
    """90th percentile (linear) of each row's finite values.

    ``values`` is ``(n, k)`` with NaN for a missing pixel; a row with fewer
    than ``needed`` finite values (or none) reads NaN. Same numbers as
    ``np.nanpercentile(values, 90, axis=1)`` at a small part of its cost:
    NaN sorts last, so the index is taken over the leading finite entries.
    """
    ordered = np.sort(values, axis=1)
    valid = np.count_nonzero(~np.isnan(values), axis=1)
    virtual = np.maximum(valid - 1, 0) * 0.9
    lo = np.floor(virtual).astype(np.intp)
    hi = np.minimum(lo + 1, np.maximum(valid - 1, 0))
    rows = np.arange(len(ordered))
    below, above = ordered[rows, lo], ordered[rows, hi]
    out = below + (above - below) * (virtual - lo).astype(ordered.dtype)
    return np.where((valid > 0) & (valid >= needed), out, np.nan)


def rain_at_points(
    rain_mm_h: np.ndarray, rows: Any, cols: Any, *, pixel_km: float,
) -> np.ndarray:
    """Rain rate at each point, mm/h, float64; NaN where it is unknown.

    ``rows`` / ``cols`` are fractional native indices as
    ``CompositeGeo.lonlat_to_grid`` gives them: whole numbers are pixel
    EDGES, so pixel ``i`` has its centre at ``i + 0.5``. A pixel outside
    the grid is missing. A point is unknown when fewer than
    :data:`RADAR_MIN_VALID` of its disc's pixels are valid.

    Cost follows the number of points, not the size of the field: only the
    pixels around each point are read, so the native field needs no copy.
    """
    rain = np.asarray(rain_mm_h)
    if rain.ndim != 2:
        raise ValueError(f"rain_mm_h must be 2-D, got {rain.ndim}-D")
    if not pixel_km > 0:
        raise ValueError(f"pixel_km must be positive, got {pixel_km}")
    r = np.atleast_1d(np.asarray(rows, dtype=np.float64))
    c = np.atleast_1d(np.asarray(cols, dtype=np.float64))
    out = np.full(r.shape, np.nan)
    height, width = rain.shape
    radius = RADAR_RADIUS_KM / float(pixel_km)
    reach = int(np.ceil(radius)) + 1
    # A point further out than the disc reaches has no pixel at all; drop it
    # (and any non-finite index) before the integer arithmetic.
    near = (
        (r > -reach) & (r < height + reach) & (c > -reach) & (c < width + reach)
    )
    if not near.any():
        return out
    r, c = r[near], c[near]
    dy, dx = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    i = np.floor(r).astype(np.intp)[:, None] + dy.ravel()
    j = np.floor(c).astype(np.intp)[:, None] + dx.ravel()
    inside = (
        (i + 0.5 - r[:, None]) ** 2 + (j + 0.5 - c[:, None]) ** 2
        <= radius ** 2 + 1e-9
    )
    on_grid = (i >= 0) & (i < height) & (j >= 0) & (j < width)
    values = np.where(
        inside & on_grid,
        rain[np.clip(i, 0, height - 1), np.clip(j, 0, width - 1)],
        np.nan,
    ).astype(np.float64)
    values[~np.isfinite(values)] = np.nan
    out[near] = p90_of_valid(values, inside.sum(axis=1) * RADAR_MIN_VALID)
    return out


# ---------------------------------------------------------------------------
# The series, and the two outcomes on it
# ---------------------------------------------------------------------------


def _prefix(flags: np.ndarray) -> np.ndarray:
    """Cumulative counts along time with one leading zero column."""
    out = np.zeros((flags.shape[0], flags.shape[1] + 1), dtype=np.int32)
    np.cumsum(flags, axis=1, dtype=np.int32, out=out[:, 1:])
    return out


@dataclass(frozen=True)
class RadarSeries:
    """Rain per station on one contiguous 10-minute frame grid.

    ``rain`` is ``(stations, frames)`` mm/h with NaN for a frame nobody
    has. Frame ``k`` is stamped ``first_sec + k * 600`` epoch seconds. A
    station's row is its position in ``station_ids``
    (:meth:`station_index`); a negative index is a station without data,
    whose outcomes are never usable.
    """

    station_ids: tuple[str, ...]
    first_sec: int
    rain: np.ndarray
    known: np.ndarray = field(init=False)
    wet: np.ndarray = field(init=False)
    #: A wet known frame whose six frames before are all known and dry.
    starts: np.ndarray = field(init=False)
    #: The frame and the six before it are known, so "did rain start
    #: here" has an answer.
    start_known: np.ndarray = field(init=False)
    _sums: dict = field(init=False, repr=False)

    def __post_init__(self) -> None:
        known = np.isfinite(self.rain)
        wet = known & (np.where(known, self.rain, 0.0) >= RADAR_WET_MM_H)
        n_wet, n_known = _prefix(wet), _prefix(known)
        before_known = np.zeros_like(known)
        before_dry = np.zeros_like(known)
        if known.shape[1] > _DRY_FRAMES:
            # Frames k-6 .. k-1, for every k that has six before it.
            before_known[:, _DRY_FRAMES:] = (
                n_known[:, _DRY_FRAMES:-1] - n_known[:, :-_DRY_FRAMES - 1]
                == _DRY_FRAMES
            )
            before_dry[:, _DRY_FRAMES:] = (
                n_wet[:, _DRY_FRAMES:-1] == n_wet[:, :-_DRY_FRAMES - 1]
            )
        starts = wet & before_known & before_dry
        start_known = known & before_known
        for name, value in (
            ("known", known), ("wet", wet), ("starts", starts),
            ("start_known", start_known),
            ("_sums", {
                "wet": n_wet, "known": n_known, "starts": _prefix(starts),
                "start_known": _prefix(start_known),
            }),
        ):
            object.__setattr__(self, name, value)

    @property
    def n_frames(self) -> int:
        return int(self.rain.shape[1])

    def station_index(self, station_ids: Sequence[str]) -> np.ndarray:
        """Row of each station id; -1 for one the series does not hold."""
        rows = {name: row for row, name in enumerate(self.station_ids)}
        return np.array(
            [rows.get(str(name), -1) for name in station_ids], dtype=np.int64,
        )

    def wet_outcome(
        self, station_idx: Any, t: Any, lead: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(y, usable)``: wet in any frame stamped in ``(t, t + lead]``.

        ``t`` is epoch seconds. Usable when a wet frame was found or every
        frame in the window is known.
        """
        return self._outcome(station_idx, t, int(lead), "wet", "known")

    def start_outcome(
        self, station_idx: Any, t: Any, lead: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(y, usable)``: a start stamped in ``(t, t + lead + 10]``.

        Usable when a start was found, or when every frame in the window
        and the six before it are known.
        """
        return self._outcome(
            station_idx, t, int(lead) + RADAR_START_TOLERANCE_MIN,
            "starts", "start_known",
        )

    def dry_before(self, station_idx: Any, t: Any) -> np.ndarray:
        """True where the six frames stamped in ``(t - 60, t]`` are all
        known and dry: rain in the next frame would be a start."""
        found, usable = self._outcome(
            station_idx,
            np.asarray(t, dtype=np.int64) - RADAR_DRY_MIN * 60,
            RADAR_DRY_MIN, "wet", "known",
        )
        return usable & (found == 0.0)

    def _outcome(
        self, station_idx: Any, t: Any, minutes: int, event: str, known: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        station = np.asarray(station_idx, dtype=np.int64)
        when = np.asarray(t, dtype=np.int64)
        station, when = np.broadcast_arrays(station, when)
        # Frames lo .. hi-1: the first stamp after t, the last at or before
        # the window's end.
        lo = (when - self.first_sec) // _FRAME_SEC + 1
        hi = (when + minutes * 60 - self.first_sec) // _FRAME_SEC + 1
        a = np.clip(lo, 0, self.n_frames)
        b = np.clip(hi, 0, self.n_frames)
        has = station >= 0
        row = np.where(has, station, 0)

        def count(name: str) -> np.ndarray:
            sums = self._sums[name]
            return sums[row, b] - sums[row, a]

        found = has & (count(event) > 0)
        # A window reaching outside the grid counts fewer known frames than
        # it is long, so it is unusable without a rule of its own.
        whole = has & (hi > lo) & (count(known) == hi - lo)
        return found.astype(np.float64), found | whole

    def onsets(self) -> dict[str, list[datetime]]:
        """Per station the start times, UTC, ascending."""
        return {
            name: [self._stamp(k) for k in np.flatnonzero(self.starts[row])]
            for row, name in enumerate(self.station_ids)
        }

    def known_until(self) -> dict[str, datetime]:
        """Per station the stamp of its last known frame."""
        return {
            name: self._stamp(int(np.flatnonzero(self.known[row])[-1]))
            for row, name in enumerate(self.station_ids)
            if self.known[row].any()
        }

    def known_grids(self) -> dict[str, Any]:
        """Per station a ``warning_score.KnownGrid`` for ``score_warnings``.

        That function asks for the window and the 60 minutes before the
        warning, which are exactly the frames :meth:`start_outcome` needs.
        """
        from .warning_score import KnownGrid

        return {
            name: KnownGrid(self.first_sec, _FRAME_SEC, self.known[row])
            for row, name in enumerate(self.station_ids)
        }

    def _stamp(self, frame: int) -> datetime:
        return datetime.fromtimestamp(
            self.first_sec + int(frame) * _FRAME_SEC, tz=timezone.utc,
        )


def radar_series(
    station_ids: Any, frame_epoch_s: Any, rain_mm_h: Any,
) -> RadarSeries:
    """Rows ``(station, frame time, rain)`` → the gridded series.

    The three arrays are parallel, in any order. A frame time is rounded
    to the 10-minute grid. Several rows for one frame: the first finite
    value counts. A frame no row has stays unknown.
    """
    ids = np.asarray(station_ids).astype(str).ravel()
    stamps = np.asarray(frame_epoch_s, dtype=np.float64).ravel()
    rain = np.asarray(rain_mm_h, dtype=np.float64).ravel()
    if not len(ids) == len(stamps) == len(rain):
        raise ValueError(
            f"parallel arrays needed, got {len(ids)} / {len(stamps)} / "
            f"{len(rain)} values"
        )
    if not len(ids):
        return RadarSeries((), 0, np.empty((0, 0)))
    names, row = np.unique(ids, return_inverse=True)
    slot = np.round(stamps / _FRAME_SEC).astype(np.int64)
    first = int(slot.min())
    grid = np.full((len(names), int(slot.max()) - first + 1), np.nan)
    good = np.flatnonzero(np.isfinite(rain))
    # Written last to first, so the first finite value is the one that stays.
    good = good[::-1]
    grid[row[good], slot[good] - first] = rain[good]
    return RadarSeries(tuple(str(n) for n in names), first * _FRAME_SEC, grid)


__all__ = [
    "RADAR_DRY_MIN",
    "RADAR_FRAME_MIN",
    "RADAR_MIN_VALID",
    "RADAR_RADIUS_KM",
    "RADAR_START_TOLERANCE_MIN",
    "RADAR_WET_MM_H",
    "RadarSeries",
    "p90_of_valid",
    "radar_series",
    "rain_at_points",
    "truth_header",
]
