"""The arrival time people read, from the served percentages.

The cases live in ``tests/fixtures/arrival_cases.json`` because the browser
computes the same number (``frontend/src/lib/nowcast/arrival.ts``) and its
test reads the same file: one of the two cannot change alone.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dmi_nowcast_core.arrival import arrival_min, point_arrival_min

CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "arrival_cases.json").read_text(),
)["cases"]
LEADS = (10, 20, 30, 45, 60)


def _p(case: dict) -> dict[int, float | None]:
    return {int(lead): p for lead, p in case["p"].items()}


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_the_shared_cases(case: dict) -> None:
    for expected, always in ((case["stated"], False), (case["always"], True)):
        got = point_arrival_min(_p(case), always=always)
        assert got == (None if expected is None else pytest.approx(expected))


def test_nan_is_no_number() -> None:
    p = {10: 0.1, 20: 0.3, 30: float("nan"), 45: 0.8, 60: 0.8}
    assert point_arrival_min(p, always=True) is None
    p = {10: 0.1, 20: 0.3, 30: 0.6, 45: 0.8, 60: float("nan")}
    assert point_arrival_min(p, always=True) is None


@pytest.mark.parametrize("always", [False, True])
def test_a_grid_is_every_place_on_its_own(always: bool) -> None:
    """The national-grid form is the one-place form, pixel by pixel."""
    rng = np.random.default_rng(3)
    p = np.maximum.accumulate(rng.random((len(LEADS), 7, 9)), axis=0)
    p[:, 0, 0] = 0.0
    p[2, 1, 1] = np.nan
    p *= rng.random((7, 9))
    grid = arrival_min(
        {lead: p[i].astype(np.float32) for i, lead in enumerate(LEADS)},
        always=always,
    )
    assert grid.shape == (7, 9)
    for row, col in np.ndindex(7, 9):
        one = point_arrival_min(
            {lead: float(np.float32(p[i, row, col])) for i, lead in enumerate(LEADS)},
            always=always,
        )
        assert (None if np.isnan(grid[row, col]) else grid[row, col]) == one
    assert np.isnan(grid[0, 0]) and np.isnan(grid[1, 1])
    assert np.isfinite(grid).any() and np.nanmin(grid) > 0 and np.nanmax(grid) < 60


def test_a_grid_from_a_model_without_a_short_lead_is_all_nan() -> None:
    p = np.full((4, 5), 0.9)
    assert np.isnan(arrival_min({20: p, 30: p, 60: p}, always=True)).all()
    assert arrival_min({20: p, 30: p, 60: p}).shape == (4, 5)
