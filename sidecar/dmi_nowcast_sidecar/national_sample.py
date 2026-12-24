"""Point sampling of the in-memory national product grids.

One function, two consumers: the ``/forecast`` endpoint (website Phase A
§A3) and the Web Push decision engine (website Phase D). Both must read a
point out of the held grids with *exactly* the same arithmetic — a
notification that fires on a different pixel than the panel shows is a
bug the user cannot diagnose — so the arithmetic lives here, once, and
the browser-side sampler (``frontend/src/lib/nowcast/sampler.ts``) mirrors
it by contract:

    native index = geo.lonlat_to_grid(lon, lat)          (fractional)
    product pixel = round(native.row / f), round(native.col / f)
    outside [0, h) × [0, w)  →  None (off coverage — never "0 %")
    NaN grid value           →  None (nodata pixel)

``f`` is the products' ``downsample_factor``; ``round`` is Python's
banker's rounding, as it always was in ``/forecast``.

The OBSERVED rain is the exception. The server knows the exact place, so
it reads the native field over the 1 km disc around it
(:func:`~dmi_nowcast_core.radar_truth.rain_at_points`) — the reading the
models are trained on and the warnings are judged by. The observed-rain
grid, the same disc centred on the product pixel, is what the browser has
to use, and the fallback here for a snapshot without the native field. The
deterministic forecast series rides the product pixel.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from dmi_nowcast_core.geo import CompositeGeo
from dmi_nowcast_core.national import NationalProducts
from dmi_nowcast_core.radar_truth import rain_at_points


@dataclass(frozen=True)
class PointSample:
    """One point's read-out of the national grids.

    ``p_rain`` is keyed by lead minutes (the products' ``leads_min``) and
    holds ``None`` for a nodata pixel at that lead. ``eta_min`` /
    ``intensity_mm_h`` are ``None`` where the grid is NaN (no ETA within
    the horizon). ``row`` / ``col`` are the product-grid pixel actually
    read, for logging and tests.

    ``observed_mm_h`` is the rain rate measured at the point by the newest
    composite — ``None`` when no observation was supplied or it is nodata
    there. It is the only field here that is not a forecast, and it speaks
    for the radar frame, which is 14-24 min old whenever anyone looks.

    ``forecast_mm_h`` is the point's DETERMINISTIC rain series, keyed by
    lead minutes and valid at ``generated_at + lead`` — so lead 0 is the
    rain rate advected to *now*, the number a "raining here now" readout
    should be based on rather than the ageing observation. ``None`` overall
    when the cycle published no series; ``None`` per lead for a nodata
    pixel or a lead whose grid was not on the product grid.
    """

    row: int
    col: int
    p_rain: dict[int, float | None]
    eta_min: float | None
    intensity_mm_h: float | None
    observed_mm_h: float | None = None
    forecast_mm_h: dict[int, float | None] | None = None


def product_pixel(
    products: NationalProducts, geo: CompositeGeo, lat: float, lon: float,
) -> tuple[int, int] | None:
    """Nearest product-grid pixel for ``(lat, lon)``; ``None`` off coverage."""
    idx = geo.lonlat_to_grid(lon, lat)
    return product_pixel_of(products, idx.row, idx.col)


def product_pixel_of(
    products: NationalProducts, row: float, col: float,
) -> tuple[int, int] | None:
    """The same pixel, from a FRACTIONAL native index already in hand.

    The cycle projects its served points once — the post-processing
    features need the native index anyway — and would otherwise pay for a
    second pyproj pass per point to come back here. The arithmetic stays
    in one place: :func:`product_pixel` is this function plus the
    projection, and the browser-side sampler mirrors this one.
    """
    f = products.downsample_factor
    r = int(round(row / f))
    c = int(round(col / f))
    h, w = products.eta_min.shape
    if not (0 <= r < h and 0 <= c < w):
        return None
    return r, c


def sample_point(
    products: NationalProducts,
    geo: CompositeGeo,
    lat: float,
    lon: float,
    *,
    observed_mm_h: np.ndarray | None = None,
    forecast_mm_h: Mapping[int, np.ndarray] | None = None,
    rain_mm_h: np.ndarray | None = None,
    pixel_km: float | None = None,
) -> PointSample | None:
    """Read every product at the nearest pixel; ``None`` when off coverage.

    ``rain_mm_h`` is the cycle's NATIVE rain field and ``pixel_km`` its
    pixel size. With both, the sample's ``observed_mm_h`` is the disc
    around the point itself; only the pixels around it are read.

    ``observed_mm_h`` is the cycle's observed-rain grid, on the same
    product grid, read only without a native field. Absent — or a
    differently-shaped grid, which would mean a caller paired two different
    reductions — the sample's ``observed_mm_h`` is ``None``: an unknown
    observation, never a dry one.

    ``forecast_mm_h`` maps lead minutes → the cycle's deterministic
    forecast grids, also on the product grid; the sample's
    ``forecast_mm_h`` is the point's rain series, valid at
    ``generated_at + lead``. Not supplied → ``None`` for the whole series
    rather than an empty dict, so "no series this cycle" and "a series with
    nothing in it" stay distinguishable. A lead whose grid is shaped
    differently is skipped entirely — unknown, never dry — in the same
    spirit as the observed shape check.
    """
    idx = geo.lonlat_to_grid(lon, lat)
    pixel = product_pixel_of(products, idx.row, idx.col)
    if pixel is None:
        return None
    row, col = pixel
    observed: float | None = None
    if rain_mm_h is not None and pixel_km is not None:
        observed = observed_at(rain_mm_h, pixel_km, [idx])[0]
    elif (
        observed_mm_h is not None
        and observed_mm_h.shape == products.eta_min.shape
    ):
        observed = finite_or_none(observed_mm_h[row, col])
    forecast: dict[int, float | None] | None = None
    if forecast_mm_h is not None:
        forecast = {
            int(lead): finite_or_none(grid[row, col])
            for lead, grid in sorted(forecast_mm_h.items())
            if getattr(grid, "shape", None) == products.eta_min.shape
        }
    return PointSample(
        row=row,
        col=col,
        p_rain={
            int(lead): finite_or_none(products.p_rain[lead][row, col])
            for lead in products.leads_min
        },
        eta_min=finite_or_none(products.eta_min[row, col]),
        intensity_mm_h=finite_or_none(products.intensity_mm_h[row, col]),
        observed_mm_h=observed,
        forecast_mm_h=forecast,
    )


def observed_at(
    rain_mm_h: np.ndarray, pixel_km: float, native: Sequence[Any],
) -> list[float | None]:
    """Observed rain at each native index (``.row`` / ``.col``), mm/h.

    The one server-side reading of "what the radar saw at this place"; an
    unknown one is ``None``, never dry.
    """
    if not native:
        return []
    values = rain_at_points(
        rain_mm_h, [idx.row for idx in native], [idx.col for idx in native],
        pixel_km=float(pixel_km),
    )
    return [finite_or_none(value) for value in values]


def finite_or_none(value: Any) -> float | None:
    """Grid sample → JSON-safe float; NaN/±inf (nodata, off-composite) → None."""
    v = float(value)
    return v if math.isfinite(v) else None


__all__ = [
    "PointSample",
    "finite_or_none",
    "observed_at",
    "product_pixel",
    "product_pixel_of",
    "sample_point",
]
