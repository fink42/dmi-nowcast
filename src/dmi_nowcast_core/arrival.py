"""When the rain arrives, read off the served model's own percentages.

``eta_min`` (:mod:`~dmi_nowcast_core.national`) is the ensemble's answer:
the first timestep at which half of the members are wet. It is right up to
about 20 minutes and typically 10 minutes too late beyond that, because a
member that never brings rain holds the half back. The post-processed model
answers "how likely is rain within L minutes" at every served lead, and those
answers say when, too: the arrival is the minute at which half of the
probability the model gives the whole horizon has been used up.

The definition, exactly:

- take ``P(rain within L)`` at the leads the model carries, already
  non-decreasing in the lead (``national.enforce_lead_monotonic``), and put
  the point (0 min, 0) in front;
- the arrival is the minute where the piecewise-linear curve through those
  points FIRST reaches half of its value at the longest lead;
- it is only stated where that longest-lead value is at least
  :data:`MIN_LONGEST_P`. Below that the model says rain is less likely than
  not, and a time for it would read as a promise. A caller that has already
  decided that rain is coming — a notification being sent — passes
  ``always=True`` and skips that condition, and only that one.

It needs a model with a lead of :data:`MAX_FIRST_LEAD_MIN` minutes or less.
A model that starts at 20 minutes says nothing about the shape before 20, so
its first segment would be a guess; no arrival is stated for one.

The minutes count from the cycle's ``generated_at``, like ``eta_min`` and the
percentages themselves.

This is a value to SHOW, never one to decide on. ``eta_min`` stays what it
was everywhere it is an input: a feature of the post-processing models, the
push engine's raining-now test, a column of the stored decision rows.

The browser computes the same thing from the percentages ``/forecast`` serves
it (``frontend/src/lib/nowcast/arrival.ts``). Both sides are tested on one set
of numbers, ``tests/fixtures/arrival_cases.json``.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

__all__ = [
    "MAX_FIRST_LEAD_MIN",
    "MIN_LONGEST_P",
    "arrival_min",
    "point_arrival_min",
]

#: The longest first lead the curve may start with, minutes.
MAX_FIRST_LEAD_MIN = 10

#: The longest-lead probability from which an arrival is stated.
MIN_LONGEST_P = 0.5


def arrival_min(
    p_by_lead: Mapping[int, Any], *, always: bool = False,
) -> np.ndarray:
    """Minutes until rain, elementwise; NaN where no arrival is stated.

    ``p_by_lead`` maps lead minutes to P(rain within the lead): one number
    per lead for one place, or one array per lead, all of one shape, for
    many places or the national grid. The result has that shape.

    ``None`` or NaN at ANY lead leaves the element without an arrival. A
    lead the model does not carry is left out of the mapping instead. The
    two are not the same thing: a hole in the middle of the curve is an
    unknown, and bridging it would hide that.

    ``always`` drops the :data:`MIN_LONGEST_P` condition; see the module
    docstring for who may ask for that. An all-zero curve still has no
    arrival — there is no moment at which it reaches half of nothing.
    """
    leads = sorted(p_by_lead)
    if not leads:
        return np.asarray(np.nan)
    p = np.stack(np.broadcast_arrays(*(
        np.asarray(
            np.nan if p_by_lead[lead] is None else p_by_lead[lead],
            dtype=np.float64,
        )
        for lead in leads
    )))
    if int(leads[0]) > MAX_FIRST_LEAD_MIN:
        return np.full(p.shape[1:], np.nan)

    longest = p[-1]
    stated = np.isfinite(p).all(axis=0) & (longest > 0.0)
    if not always:
        stated &= longest >= MIN_LONGEST_P

    minutes = np.asarray([0, *leads], dtype=np.float64)
    curve = np.concatenate([np.zeros_like(p[:1]), p])
    half = longest / 2.0
    # The first point at or above half. Never the added (0, 0) where an
    # arrival is stated, so there is always a point before it.
    after = np.asarray(np.maximum(np.argmax(curve >= half, axis=0), 1))
    before = after - 1
    p_after = np.take_along_axis(curve, after[None], axis=0)[0]
    p_before = np.take_along_axis(curve, before[None], axis=0)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        value = minutes[before] + (
            (minutes[after] - minutes[before])
            * (half - p_before) / (p_after - p_before)
        )
    return np.where(stated, value, np.nan)


def point_arrival_min(
    p_by_lead: Mapping[int, float | None], *, always: bool = False,
) -> float | None:
    """:func:`arrival_min` for one place, ``None`` where none is stated."""
    value = float(arrival_min(p_by_lead, always=always))
    return value if np.isfinite(value) else None
