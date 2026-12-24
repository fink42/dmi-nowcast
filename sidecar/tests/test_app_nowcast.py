"""A3 — /nowcast/* artifact serving + /forecast point lookup (Phase A §A3).

Fully synthetic, mirroring the suite's conventions:

- artifact/manifest serving is tested against fake files written straight
  into the nowcast dir (the A2 writer has its own tests),
- /forecast runs against a hand-built :class:`NationalProducts` (no STEPS)
  plus a :class:`CompositeGeo` from the same tiny synthetic ODIM composite
  helper ``test_compute_ensemble.py`` uses (64×64 @ 500 m centred on the
  test home, so the home pixel is exactly the grid centre),
- bearer behaviour matches ``test_app.py``'s ``require_api_key`` coverage:
  no-op when ``server.api_key`` is unset, enforced on the §A3 endpoints
  when set, legacy read endpoints untouched.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pyproj import CRS, Transformer

from dmi_nowcast_core.geo import CompositeGeo
from dmi_nowcast_core.national import NationalProducts
from dmi_nowcast_core.parse import parse_composite
from dmi_nowcast_core.radar_truth import rain_at_points
from dmi_nowcast_sidecar.app import _safe_nowcast_name, create_app
from dmi_nowcast_sidecar.compute import CycleEngine, NationalSnapshot
from dmi_nowcast_sidecar.config import Config
from dmi_nowcast_sidecar.national_sample import sample_point

# Same home as ``minimal_config`` (conftest.py); the synthetic grid is built
# so this point lands exactly at its centre (adapted from
# test_compute_ensemble.py).
HOME_LON, HOME_LAT = 10.32, 55.33
DMI_PROJ = "+proj=stere +lat_0=56 +lon_0=10.5666 +lat_ts=56 +ellps=WGS84 +units=m +no_defs"
GRID_PX = 64          # native synthetic grid — 64×64 @ 500 m = 32×32 km
PIXEL_M = 500.0
GAIN, OFFSET = 0.5, -32.0
NODATA, UNDETECT = 255, 0

DOWNSAMPLE = 4
GRID_DS = GRID_PX // DOWNSAMPLE           # 16×16 product grids
CENTRE_DS = (GRID_PX // 2) // DOWNSAMPLE  # home pixel on the product grid
NAN_PIXEL = (2, 3)                        # downsampled pixel forced to NaN
OBSERVED_MM_H = 1.25                      # observed rain on the product grid
#: Deterministic forecast rain per lead. Lead 0 is valid at GENERATED_AT —
#: a wet "now" against a drier radar frame, which is the whole point of the
#: series: the composite is 14-24 min old whenever a viewer looks.
FORECAST_MM_H = {0: 3.5, 10: 2.0, 20: 0.0}

RADAR_TS = datetime(2026, 8, 28, 12, 0, tzinfo=timezone.utc)
GENERATED_AT = datetime(2026, 8, 28, 12, 14, 30, tzinfo=timezone.utc)
STAMP = "202608281200"

# Tiny valid 1x1 transparent PNG (same bytes test_frames.py uses).
PNG_BYTES = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000a49444154789c63000000000200013e9a3a200000000049454e44ae426082"
)


# ---------------------------------------------------------------------------
# Synthetic ODIM helper (adapted from test_compute_ensemble.py) — only used
# to build a CompositeGeo through the production parse path.
# ---------------------------------------------------------------------------

def _corners_lonlat() -> dict[str, tuple[float, float]]:
    """Grid corners such that home sits exactly at the grid centre."""
    crs = CRS.from_proj4(DMI_PROJ)
    to_proj = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    x_home, y_home = to_proj.transform(HOME_LON, HOME_LAT)
    half = GRID_PX / 2 * PIXEL_M
    return {
        "UL": to_wgs.transform(x_home - half, y_home + half),
        "UR": to_wgs.transform(x_home + half, y_home + half),
        "LL": to_wgs.transform(x_home - half, y_home - half),
        "LR": to_wgs.transform(x_home + half, y_home - half),
    }


def _write_composite(path: Path, ts: datetime, dbz_value: float) -> None:
    """Write a minimal DMI-style ODIM HDF5 composite (uniform ``dbz_value``)."""
    raw_value = int(round((dbz_value - OFFSET) / GAIN))
    assert UNDETECT < raw_value < NODATA
    raw = np.full((GRID_PX, GRID_PX), raw_value, dtype=np.uint8)
    corners = _corners_lonlat()
    with h5py.File(path, "w") as h5:
        what = h5.create_group("what")
        what.attrs["gain"] = GAIN
        what.attrs["offset"] = OFFSET
        what.attrs["nodata"] = NODATA
        what.attrs["undetect"] = UNDETECT
        what.attrs["date"] = ts.strftime("%Y%m%d").encode()
        what.attrs["time"] = ts.strftime("%H%M%S").encode()
        what.attrs["product"] = b"DBZH"
        where = h5.create_group("where")
        where.attrs["projdef"] = DMI_PROJ.encode()
        where.attrs["xscale"] = PIXEL_M
        where.attrs["yscale"] = PIXEL_M
        for name, (lon, lat) in corners.items():
            where.attrs[f"{name}_lon"] = lon
            where.attrs[f"{name}_lat"] = lat
        how = h5.create_group("how")
        how.attrs["zr-a"] = 200.0
        how.attrs["zr-b"] = 1.6
        h5.create_group("dataset1").create_group("data1").create_dataset(
            "data", data=raw,
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _grid(value: float) -> np.ndarray:
    g = np.full((GRID_DS, GRID_DS), value, dtype=np.float32)
    g[NAN_PIXEL] = np.nan
    return g


@pytest.fixture
def products() -> NationalProducts:
    """Hand-built products: uniform known values, one NaN pixel."""
    return NationalProducts(
        p_rain={10: _grid(0.625), 20: _grid(0.75)},
        eta_min=_grid(6.0),
        intensity_mm_h=_grid(2.5),
        leads_min=(10, 20),
        threshold_mm_h=0.5,
        timestep_min=5.0,
        frame_age_min=2.0,
        downsample_factor=DOWNSAMPLE,
        n_members=8,
    )


@pytest.fixture
def geo(tmp_path: Path) -> CompositeGeo:
    path = tmp_path / "geo_composite.h5"
    _write_composite(path, RADAR_TS, 30.0)
    return CompositeGeo(parse_composite(path))


@pytest.fixture
def observed() -> np.ndarray:
    """Observed rain on the same product grid; NaN at the same nodata pixel."""
    return _grid(OBSERVED_MM_H)


@pytest.fixture
def forecast_grids() -> dict[int, np.ndarray]:
    """Deterministic forecast grids, same product grid and nodata pixel."""
    return {lead: _grid(value) for lead, value in FORECAST_MM_H.items()}


@pytest.fixture
def engine(
    minimal_config: Config,
    geo: CompositeGeo,
    products: NationalProducts,
    observed: np.ndarray,
    forecast_grids: dict[int, np.ndarray],
) -> CycleEngine:
    """Engine with synthetic geo + national products already 'computed'."""
    eng = CycleEngine(minimal_config)
    eng._basemap_attempted = True  # never fetch OSM
    eng._geo = geo
    eng._national_latest = NationalSnapshot(
        products, RADAR_TS, observed, forecast_grids, GENERATED_AT,
    )
    return eng


@pytest.fixture
def client(minimal_config: Config, engine: CycleEngine):
    app = create_app(minimal_config, engine=engine, auto_start_scheduler=False)
    with TestClient(app) as c:
        yield c


def _nowcast_dir(config: Config) -> Path:
    return config.storage.data_dir / "nowcast"


def _seed_artifacts(config: Config) -> dict:
    """Write a fake stamped PNG + stamped and stable manifests; return the
    manifest dict."""
    out = _nowcast_dir(config)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "cycle": STAMP,
        "radar_ts_utc": RADAR_TS.isoformat(),
        "artifacts": [{"filename": f"p_rain_10min_{STAMP}.png"}],
    }
    payload = json.dumps(manifest).encode()
    (out / f"p_rain_10min_{STAMP}.png").write_bytes(PNG_BYTES)
    (out / f"manifest_{STAMP}.json").write_bytes(payload)
    (out / "manifest.json").write_bytes(payload)
    return manifest


def _write_minimal_state(config: Config, confidence: float):
    """Persist a minimal valid state.json so /forecast can source confidence."""
    from dmi_nowcast_sidecar.state_schema import (
        CalibrationBlock,
        DiagnosticsBlock,
        ForecastBlock,
        HomeBlock,
        MotionBlock,
        NowBlock,
        RadarBlock,
        State,
    )
    from dmi_nowcast_sidecar.storage import StateStore

    state = State(
        generated_at=RADAR_TS,
        radar=RadarBlock(latest_ts=RADAR_TS, data_age_minutes=2.0),
        home=HomeBlock(lat=HOME_LAT, lon=HOME_LON, radius_km=1.0),
        now=NowBlock(
            rain_rate_mm_h=0.0, rain_rate_p90_mm_h=0.0,
            raining=False, raining_hysteresis_state="dry",
        ),
        forecast=ForecastBlock(
            method="farneback", rain_incoming=False, eta_minutes=None,
            eta_p50_window_min=None, peak_intensity_mm_h=0.0,
            peak_lead_min=0, per_lead=[],
        ),
        motion=MotionBlock(
            dy_px_per_min=0.0, dx_px_per_min=0.0,
            speed_km_per_h=0.0, bearing_deg_from=0.0,
        ),
        confidence=confidence,
        calibration=CalibrationBlock(
            fitted_at=None, n_events=None, brier_before=None, brier_after=None,
        ),
        diagnostics=DiagnosticsBlock(
            cycle_ms=0.0, fetch_ms=0.0, compute_ms=0.0, render_ms=0.0,
        ),
    )
    StateStore(config.storage.data_dir).write(state)
    return state


# ---------------------------------------------------------------------------
# _safe_nowcast_name — allow-list guard
# ---------------------------------------------------------------------------

def test_safe_nowcast_name_accepts_stamped_artifacts() -> None:
    assert _safe_nowcast_name(f"p_rain_10min_{STAMP}.png")
    assert _safe_nowcast_name(f"eta_{STAMP}.png")
    assert _safe_nowcast_name(f"intensity_{STAMP}.png")
    assert _safe_nowcast_name(f"overlay_now_{STAMP}.png")
    assert _safe_nowcast_name(f"overlay_45min_{STAMP}.png")
    assert _safe_nowcast_name(f"manifest_{STAMP}.json")
    # R2 motion grids — underscores only, so the existing regex serves them.
    assert _safe_nowcast_name(f"motion_east_kmh_{STAMP}.png")
    assert _safe_nowcast_name(f"motion_north_kmh_{STAMP}.png")


def test_safe_nowcast_name_rejects_alias_traversal_and_junk() -> None:
    # The stable alias must never flow through the immutable route.
    assert not _safe_nowcast_name("manifest.json")
    assert not _safe_nowcast_name("../etc/passwd")
    assert not _safe_nowcast_name(f"../p_rain_10min_{STAMP}.png")
    assert not _safe_nowcast_name(f"p_rain_10min_{STAMP}.png/../")
    assert not _safe_nowcast_name(f"p_rain_10min_{STAMP}.PNG")   # uppercase ext
    assert not _safe_nowcast_name(f"p_rain_10min_{STAMP}.exe")   # wrong ext
    assert not _safe_nowcast_name("p_rain_10min_2026082812.png") # 10-digit stamp
    assert not _safe_nowcast_name(f"p_rain_10min_{STAMP}.png.json")
    assert not _safe_nowcast_name(f"_hidden_{STAMP}.png")        # non-alnum lead
    assert not _safe_nowcast_name(f"{STAMP}.png")                # no stem
    assert not _safe_nowcast_name("state.json")
    assert not _safe_nowcast_name("")


# ---------------------------------------------------------------------------
# GET /nowcast/manifest.json — stable alias
# ---------------------------------------------------------------------------

def test_nowcast_manifest_503_before_first_cycle(client: TestClient) -> None:
    r = client.get("/nowcast/manifest.json")
    assert r.status_code == 503
    assert "first national cycle" in r.json()["detail"]


def test_nowcast_manifest_served_with_short_cache(
    minimal_config: Config, client: TestClient,
) -> None:
    manifest = _seed_artifacts(minimal_config)
    r = client.get("/nowcast/manifest.json")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/json"
    assert r.headers["cache-control"] == "public, max-age=30"
    # The alias is rewritten each cycle — it must never be immutable.
    assert "immutable" not in r.headers["cache-control"]
    assert r.json() == manifest


# ---------------------------------------------------------------------------
# GET /nowcast/{filename} — cycle-stamped artifacts
# ---------------------------------------------------------------------------

def test_nowcast_artifact_png_served_immutable(
    minimal_config: Config, client: TestClient,
) -> None:
    _seed_artifacts(minimal_config)
    r = client.get(f"/nowcast/p_rain_10min_{STAMP}.png")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.headers["cache-control"] == "public, max-age=300, immutable"
    assert r.content == PNG_BYTES


def test_nowcast_stamped_manifest_served_immutable(
    minimal_config: Config, client: TestClient,
) -> None:
    manifest = _seed_artifacts(minimal_config)
    r = client.get(f"/nowcast/manifest_{STAMP}.json")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/json"
    assert r.headers["cache-control"] == "public, max-age=300, immutable"
    assert r.json() == manifest


def test_nowcast_artifact_bad_name_400(
    minimal_config: Config, client: TestClient,
) -> None:
    _seed_artifacts(minimal_config)
    assert client.get("/nowcast/etc..").status_code == 400
    assert client.get(f"/nowcast/p_rain_10min_{STAMP}.exe").status_code == 400
    assert client.get("/nowcast/state.json").status_code == 400
    # Percent-encoded traversal: depending on client/router normalisation this
    # is rejected by the guard (400) or never matches a route (404) — either
    # way the file must not be served.
    r = client.get("/nowcast/%2e%2e%2fstate.json")
    assert r.status_code in (400, 404)


def test_nowcast_artifact_missing_404(
    minimal_config: Config, client: TestClient,
) -> None:
    _seed_artifacts(minimal_config)
    r = client.get("/nowcast/p_rain_60min_209912310000.png")
    assert r.status_code == 404


# ---------------------------------------------------------------------------
# GET /forecast — point lookup into the in-memory national products
# ---------------------------------------------------------------------------

def test_forecast_503_before_first_national_cycle(
    minimal_config: Config,
) -> None:
    """Fresh engine: no geo, no products → 503 with a clear detail."""
    app = create_app(minimal_config, auto_start_scheduler=False)
    with TestClient(app) as c:
        r = c.get("/forecast", params={"lat": HOME_LAT, "lon": HOME_LON})
        assert r.status_code == 503
        assert "first national cycle" in r.json()["detail"]


def test_forecast_values_at_known_pixel(client: TestClient) -> None:
    """Home sits at the product-grid centre; every grid has a known value."""
    r = client.get("/forecast", params={"lat": HOME_LAT, "lon": HOME_LON})
    assert r.status_code == 200
    assert r.headers["cache-control"] == "public, max-age=30"
    body = r.json()
    assert body["lat"] == HOME_LAT
    assert body["lon"] == HOME_LON
    # UTC ISO 8601 with explicit offset, equal to the products' radar time.
    assert body["radar_ts_utc"].endswith(("Z", "+00:00"))
    assert datetime.fromisoformat(body["radar_ts_utc"]) == RADAR_TS
    assert body["n_members"] == 8
    assert body["calibrated"] is False
    # ``p_post`` is additive and null here: this engine has no fitted
    # post-processing model, which is the pre-Phase-H answer exactly.
    assert body["per_lead"] == [
        {"lead_min": 10, "p_rain": pytest.approx(0.625), "p_post": None},
        {"lead_min": 20, "p_rain": pytest.approx(0.75), "p_post": None},
    ]
    assert body["probability_source"] == "curve"
    assert body["postprocess_fitted_at_utc"] is None
    assert body["eta_min"] == pytest.approx(6.0)
    assert body["intensity_mm_h"] == pytest.approx(2.5)
    # The observation, on the same pixel as every forecast product.
    assert body["observed_mm_h"] == pytest.approx(OBSERVED_MM_H)
    # No state.json written yet → confidence is null, not fabricated.
    assert body["confidence"] is None


def test_forecast_confidence_from_state(
    minimal_config: Config, client: TestClient,
) -> None:
    """Confidence is the scalar of the state /state.json serves — cached on
    app.state when a cycle completes, never re-read per request (R2)."""
    from dmi_nowcast_sidecar.app import _on_cycle_complete
    from dmi_nowcast_sidecar.compute import CycleResult

    state = _write_minimal_state(minimal_config, confidence=0.71)
    # On disk but no cycle completed since start-up: not read per request.
    r = client.get("/forecast", params={"lat": HOME_LAT, "lon": HOME_LON})
    assert r.status_code == 200
    assert r.json()["confidence"] is None

    _on_cycle_complete(client.app, CycleResult(state=state))
    r = client.get("/forecast", params={"lat": HOME_LAT, "lon": HOME_LON})
    assert r.json()["confidence"] == pytest.approx(0.71)


def test_forecast_confidence_is_seeded_from_disk_at_startup(
    minimal_config: Config, engine: CycleEngine,
) -> None:
    _write_minimal_state(minimal_config, confidence=0.42)
    app = create_app(minimal_config, engine=engine, auto_start_scheduler=False)
    with TestClient(app) as c:
        r = c.get("/forecast", params={"lat": HOME_LAT, "lon": HOME_LON})
        assert r.json()["confidence"] == pytest.approx(0.42)


def test_forecast_nan_pixel_returns_nulls(
    client: TestClient, geo: CompositeGeo,
) -> None:
    """A NaN (off-composite) pixel yields nulls, never NaN-in-JSON."""
    # Downsampled NAN_PIXEL (r, c) ↔ native (r·f, c·f) exactly.
    lon, lat = geo.grid_to_lonlat(
        NAN_PIXEL[0] * DOWNSAMPLE, NAN_PIXEL[1] * DOWNSAMPLE,
    )
    r = client.get("/forecast", params={"lat": lat, "lon": lon})
    assert r.status_code == 200
    body = r.json()
    assert [e["p_rain"] for e in body["per_lead"]] == [None, None]
    assert body["eta_min"] is None
    assert body["intensity_mm_h"] is None
    # A nodata pixel is an UNKNOWN observation, never a dry one.
    assert body["observed_mm_h"] is None
    # Same for every lead of the deterministic series: the leads are still
    # listed (the cycle did publish a series), each with a null value.
    assert [e["mm_h"] for e in body["forecast_mm_h"]] == [None, None, None]
    # Grid-independent fields still present.
    assert body["n_members"] == 8


def test_forecast_without_an_observed_grid_serves_null(
    minimal_config: Config, engine: CycleEngine, products: NationalProducts,
) -> None:
    """A cycle whose observed reduction failed still serves every forecast
    field — the observation is additive, not load-bearing. The plain tuple
    is the pre-observation snapshot shape, which must keep working."""
    engine._national_latest = (products, RADAR_TS)
    app = create_app(minimal_config, engine=engine, auto_start_scheduler=False)
    with TestClient(app) as c:
        r = c.get("/forecast", params={"lat": HOME_LAT, "lon": HOME_LON})
    assert r.status_code == 200
    body = r.json()
    assert body["observed_mm_h"] is None
    # The deterministic series and its clock are additive in exactly the
    # same way — an older snapshot object simply has neither.
    assert body["forecast_mm_h"] is None
    assert body["generated_at_utc"] is None
    assert body["eta_min"] == pytest.approx(6.0)


def test_forecast_serves_the_deterministic_rain_series(
    client: TestClient,
) -> None:
    """The point's rain series on the viewer's clock: ascending leads from
    0, each valid at generated_at + lead, lead 0 valid NOW. This is what a
    "raining here now" headline reads — ``observed_mm_h`` speaks for a
    radar frame 14-24 min in the past."""
    r = client.get("/forecast", params={"lat": HOME_LAT, "lon": HOME_LON})
    assert r.status_code == 200
    body = r.json()
    assert datetime.fromisoformat(body["generated_at_utc"]) == GENERATED_AT

    series = body["forecast_mm_h"]
    assert [e["lead_min"] for e in series] == [0, 10, 20]
    assert [e["mm_h"] for e in series] == [
        pytest.approx(FORECAST_MM_H[lead]) for lead in (0, 10, 20)
    ]
    valid = [datetime.fromisoformat(e["valid_ts_utc"]) for e in series]
    assert valid[0] == GENERATED_AT
    assert valid == [GENERATED_AT + timedelta(minutes=lead)
                     for lead in (0, 10, 20)]
    # The whole incident in one assertion: the radar frame says it is
    # raining at the point, the field advected to now says it still is,
    # and the two are different numbers on different clocks.
    assert body["observed_mm_h"] == pytest.approx(OBSERVED_MM_H)
    assert series[0]["mm_h"] != pytest.approx(body["observed_mm_h"])


def test_forecast_out_of_grid_400(client: TestClient) -> None:
    """Valid lat/lon far off the 32×32 km synthetic composite → 400."""
    r = client.get("/forecast", params={"lat": 45.0, "lon": -30.0})
    assert r.status_code == 400
    assert "outside" in r.json()["detail"]


def test_forecast_invalid_params_422(client: TestClient) -> None:
    assert client.get("/forecast").status_code == 422
    assert client.get("/forecast", params={"lat": HOME_LAT}).status_code == 422
    assert client.get(
        "/forecast", params={"lat": "abc", "lon": HOME_LON},
    ).status_code == 422
    assert client.get(
        "/forecast", params={"lat": 95.0, "lon": HOME_LON},
    ).status_code == 422
    assert client.get(
        "/forecast", params={"lat": HOME_LAT, "lon": 181.0},
    ).status_code == 422


# ---------------------------------------------------------------------------
# sample_point — the one arithmetic /forecast and the push engine share
# ---------------------------------------------------------------------------

def _home_sample(products, geo, **kwargs):
    sample = sample_point(products, geo, HOME_LAT, HOME_LON, **kwargs)
    assert sample is not None
    return sample


def test_sample_point_series_is_none_when_none_is_supplied(
    products: NationalProducts, geo: CompositeGeo,
) -> None:
    """No series this cycle and a series with nothing in it must stay
    distinguishable, so the default is None rather than {}."""
    sample = _home_sample(products, geo)
    assert sample.forecast_mm_h is None
    assert _home_sample(products, geo, forecast_mm_h={}).forecast_mm_h == {}


def test_sample_point_reads_the_observation_at_the_place_itself(
    products: NationalProducts, geo: CompositeGeo,
) -> None:
    """With the native field the observation is the 1 km disc around the
    point, not the nearest product pixel's — and it wins over the grid."""
    home = geo.lonlat_to_grid(HOME_LON, HOME_LAT)
    native = np.zeros(geo.composite.reflectivity_dbz.shape, np.float32)
    # A shower whose centre is 1.5 pixels south-east of the place.
    r, c = int(home.row), int(home.col)
    native[r - 1:r + 5, c - 1:c + 5] = 4.0
    grid = np.full_like(products.eta_min, 9.0)
    pixel_km = geo.composite.xscale_m / 1000.0

    sample = _home_sample(
        products, geo, observed_mm_h=grid, rain_mm_h=native, pixel_km=pixel_km,
    )
    expected = rain_at_points(
        native, [home.row], [home.col], pixel_km=pixel_km,
    )[0]
    assert sample.observed_mm_h == expected
    # Without it, the grid is the fallback; without either, unknown.
    assert _home_sample(products, geo, observed_mm_h=grid).observed_mm_h == 9.0
    assert _home_sample(products, geo).observed_mm_h is None
    # Nodata at the place is unknown, never the grid's answer.
    native[:] = np.nan
    assert _home_sample(
        products, geo, observed_mm_h=grid, rain_mm_h=native, pixel_km=pixel_km,
    ).observed_mm_h is None


def test_sample_point_series_reads_the_same_pixel_as_every_product(
    products: NationalProducts, geo: CompositeGeo,
    forecast_grids: dict[int, np.ndarray],
) -> None:
    sample = _home_sample(products, geo, forecast_mm_h=forecast_grids)
    assert (sample.row, sample.col) == (CENTRE_DS, CENTRE_DS)
    assert sample.forecast_mm_h == {
        lead: pytest.approx(value) for lead, value in FORECAST_MM_H.items()
    }
    assert list(sample.forecast_mm_h) == sorted(FORECAST_MM_H)


def test_sample_point_series_is_none_per_lead_on_a_nodata_pixel(
    products: NationalProducts, geo: CompositeGeo,
    forecast_grids: dict[int, np.ndarray],
) -> None:
    """A NaN pixel is an unknown forecast, never a dry one."""
    lon, lat = geo.grid_to_lonlat(
        NAN_PIXEL[0] * DOWNSAMPLE, NAN_PIXEL[1] * DOWNSAMPLE,
    )
    sample = sample_point(
        products, geo, lat, lon, forecast_mm_h=forecast_grids,
    )
    assert sample is not None
    assert sample.forecast_mm_h == {lead: None for lead in FORECAST_MM_H}


def test_sample_point_skips_a_lead_on_the_wrong_grid(
    products: NationalProducts, geo: CompositeGeo,
    forecast_grids: dict[int, np.ndarray],
) -> None:
    """A grid from a different reduction would read a different place on
    the map. Drop the lead as unknown rather than report a wrong number —
    the same rule the observed grid follows."""
    mixed = dict(forecast_grids)
    mixed[10] = np.zeros((GRID_PX, GRID_PX), dtype=np.float32)
    sample = _home_sample(products, geo, forecast_mm_h=mixed)
    assert set(sample.forecast_mm_h) == {0, 20}
    assert 10 not in sample.forecast_mm_h


# ---------------------------------------------------------------------------
# Bearer behaviour — same optional require_api_key as the write endpoints
# ---------------------------------------------------------------------------

def test_bearer_enforced_on_all_three_when_key_set(
    minimal_config: Config, engine: CycleEngine,
) -> None:
    minimal_config.server.api_key = "secret-123"
    _seed_artifacts(minimal_config)
    app = create_app(minimal_config, engine=engine, auto_start_scheduler=False)
    auth = {"Authorization": "Bearer secret-123"}
    with TestClient(app) as c:
        for url in (
            "/nowcast/manifest.json",
            f"/nowcast/p_rain_10min_{STAMP}.png",
            f"/forecast?lat={HOME_LAT}&lon={HOME_LON}",
        ):
            assert c.get(url).status_code == 401
            assert c.get(
                url, headers={"Authorization": "Bearer wrong"},
            ).status_code == 401
            assert c.get(url, headers=auth).status_code == 200
        # Legacy read endpoints stay open (HA polls them unauthenticated):
        # 503 (no state yet), never 401.
        assert c.get("/state.json").status_code == 503


def test_bearer_noop_when_key_unset(
    minimal_config: Config, client: TestClient,
) -> None:
    """LAN-trust default: everything already exercised unauthenticated above;
    spot-check one artifact URL explicitly."""
    _seed_artifacts(minimal_config)
    assert minimal_config.server.api_key is None
    assert client.get("/nowcast/manifest.json").status_code == 200
