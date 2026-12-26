"""One nowcast cycle — fetch → compute → emit ``state.json``.

The cycle reuses ``dmi_nowcast_core`` for the actual algorithm; the
sidecar's job is orchestration:

- Drive the DMI API via :class:`AsyncDMIClient`
- Persist per-cycle state (raining_now hysteresis, rain_incoming streak)
  across firings of the scheduler
- Apply the calibration curves
- Marshal results into the ``state.json`` schema

The STEPS ensemble (vendored pysteps subset) runs inside the cycle when
``forecast.steps.enabled`` and at least 3 frames are available — see
``_run_steps_ensemble`` and website Phase A plan §A0. Ensemble output is
additive on ``state.json`` (``p_ensemble``, ``probabilistic`` block); any
ensemble failure falls back to the deterministic-only state unchanged.
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import structlog

from dmi_nowcast_core import postprocess as core_postprocess
from dmi_nowcast_core.advect import advect_field_series
from dmi_nowcast_core.basemap import build_basemap
from dmi_nowcast_core.cache import CacheConfig, DiskCache
from dmi_nowcast_core.calibrate import IsotonicCalibrator, load_calibration_curves
from dmi_nowcast_core.confidence import (
    compute_confidence,
    intensity_volatility_from_disc,
    motion_divergence,
)
from dmi_nowcast_core.corpus import CorpusArchiver
from dmi_nowcast_core.dense_flow import (
    DEFAULT_FLOW_VARIANT,
    DenseFlowUnavailable,
    dense_flow,
    estimate_motion,
)
from dmi_nowcast_core.fetch import AsyncDMIClient, RadarFeature
from dmi_nowcast_core.geo import CompositeGeo
from dmi_nowcast_core.motion import phase_correlation_shift
from dmi_nowcast_core.national import (
    NationalProducts,
    enforce_lead_monotonic,
    motion_grids_kmh,
    national_products,
    observed_rain_grid,
)
from dmi_nowcast_core.parse import RadarComposite, parse_composite
from dmi_nowcast_core.probabilistic import (
    aggregate_at_home,
    frame_age_corrected_leads,
    run_ensemble,
)
from dmi_nowcast_core.product_pairs import nearest_radar_km
from dmi_nowcast_core.raining_now import RainingNow, RainingNowConfig
from dmi_nowcast_core.sample import sample_disc
from dmi_nowcast_core.transform import dbz_to_rain_rate

from .config import Config
from .eta_smoother import EtaSmoother
from .gauge_history import GaugeCycleRead, build_gauge_history
from .lightning_tracker import LightningTracker
from .national_artifacts import write_national_artifacts
from .national_sample import finite_or_none, observed_at, product_pixel_of
from .push.paths import resolved_onset_model_path, resolved_postprocess_path
from .push.postprocess import (
    CyclePostprocess,
    PostprocessContext,
    PostprocessTable,
    build_cycle_postprocess,
    point_key,
    score_point,
)
from .render import LOOP_FORECAST_LEADS_MIN, loop_horizons_minutes, render_frames
from .strike_archive import StrikeArchive
from .state_schema import (
    CalibrationBlock,
    DiagnosticsBlock,
    ForecastBlock,
    HomeBlock,
    MotionBlock,
    NowBlock,
    PerLeadEntry,
    ProbabilisticBlock,
    RadarBlock,
    State,
)
from .storage import StateStore
from .workers import run_in_pool

_log = structlog.get_logger(__name__)

# Per-pixel motion clip (in px per frame). Same value the integration uses;
# guards against optical-flow noise spikes that would otherwise blow up
# ``advect_field``. 30 px at 500 m/pixel = 15 km per inter-frame interval,
# i.e. ~180 km/h cell motion — generous upper bound for real weather.
_MAX_PX_PER_FRAME = 30.0

# 8-point compass for the motion arrow caption.
_COMPASS_LABELS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")

# The STEPS ensemble horizon is ``forecast.steps.horizon_min`` (config),
# measured from RADAR-FRAME time — the ensemble's timesteps count from the
# frame while every served lead counts from now, so the horizon must cover
# the longest served lead plus the frame age at compute (14–18 min live).
# The timestep is DERIVED per cycle from the measured inter-frame spacing
# (Phase B addendum 2026-08-29: fullRange-only frames arrive every ~10 min),
# with n_timesteps = ceil(horizon_min / timestep) keeping the horizon fixed.

# Expected spacing between consecutive fullRange composites (DMI publishes
# fullRange at minutes :x0). Used only as the fallback when the measured
# inter-frame dt is degenerate (<= 0, i.e. duplicate timestamps).
_EXPECTED_FRAME_INTERVAL_MIN = 10.0


def _bearing_compass_label(dy_per_min: float, dx_per_min: float) -> str:
    """8-point compass direction the rain is coming FROM (NE, S, …).

    Mirrors :func:`custom_components.dmi_rain_incoming.coordinator._bearing_from_label`
    so the sidecar renders the same arrow labels the HA integration used to
    show. Returns "" if motion is exactly zero.
    """
    if dy_per_min == 0.0 and dx_per_min == 0.0:
        return ""
    rev_dy, rev_dx = -dy_per_min, -dx_per_min
    bearing = math.degrees(math.atan2(rev_dx, -rev_dy)) % 360.0
    idx = int(round(bearing / 45.0)) % 8
    return _COMPASS_LABELS[idx]


#: Hard cap on the points one cycle computes post-processing features
#: for. ``push.max_subscriptions`` is 200 and the gauge scoreboard adds
#: ~103 stations, so the real number is a few hundred; this only exists so
#: a misconfigured point source cannot turn a cheap step into a cycle-long
#: one. Anything past it is dropped, loudly.
_MAX_POSTPROCESS_POINTS = 2000


@dataclass(frozen=True)
class PointProducts:
    """Per-point reads of one cycle's national grids.

    Taken at the ONE moment both halves exist together: inside
    ``_run_steps_ensemble``, after ``national_products`` and *before*
    ``_calibrate_national`` replaces each ``p_rain`` grid with its
    calibrated twin. ``raw_frac_<lead>`` is the post-processing model's
    main predictor and the calibrated ``p_rain_<lead>`` is the baseline it
    has to beat, so both have to survive that swap — exactly as the replay
    keeps ``raw_p_rain`` by reference across the same line.

    ``pixels`` is the product-grid pixel each point read, carried so the
    rest of the cycle reads the same one without a second projection pass.

    ``raw_grids`` is the whole RAW ``p_rain`` grid set, by reference and
    only when a model is loaded. A point the cycle never heard of — the
    pixel a website visitor clicks — has to read its own fraction off the
    same grids the served points read theirs off, and after
    ``_calibrate_national`` those numbers exist nowhere else. ``None``
    when no model is loaded, which is when nothing could ask.
    """

    pixels: tuple[tuple[int, int] | None, ...]
    raw_fractions: dict[int, tuple[float | None, ...]]
    raw_grids: dict[int, np.ndarray] | None = None
    #: v2/F4 — ``{column: per-point array}`` for the ensemble-shape
    #: features (``ens_mean_<lead>``, ``ens_p90_<lead>``,
    #: ``ens_eta_spread_min``), taken off the ensemble array in the same
    #: pass as the fractions above and before it is dropped. Empty when
    #: the cycle had no ensemble to read.
    ens_features: dict[str, np.ndarray] = field(default_factory=dict)
    #: Review R4a — the same ensemble-shape columns at EVERY product pixel
    #: (``ensemble_grid_features``), for the on-demand ``/forecast`` path.
    #: Kept only beside ``raw_grids`` (i.e. only while a model is loaded):
    #: ~9.4 MB of float32 at 432×496 and 5 leads. None when not kept or
    #: when the reduction failed.
    ens_grids: dict[str, np.ndarray] | None = None


@dataclass(frozen=True)
class PointPostprocess:
    """One point's post-processed probabilities, however they were obtained.

    ``p_post`` is keyed by lead minutes, ``None`` at a lead the model has
    nothing to say about. ``reused`` records which of the two paths
    answered — the cycle's own table for a point it already scored, or a
    feature row assembled on demand — because "the panel and the
    notification agree" is only a true statement while the first path is
    the one a subscriber's point takes.
    """

    p_post: dict[int, float | None]
    fitted_at_utc: str | None
    reused: bool
    #: What the model was fitted against, ``"radar"`` or ``"gauge"``.
    truth: str | None = None

    @property
    def active(self) -> bool:
        """Did the model actually produce a number for this point?"""
        return any(value is not None for value in self.p_post.values())


@dataclass(frozen=True)
class EnsembleOutcome:
    """Home-reduced STEPS ensemble result for one cycle (plan §A0).

    Only derived scalars — the ensemble array itself is dropped inside
    ``_run_steps_ensemble`` as soon as the home reduction is done (the
    national-products consumer arrives in package A1).
    """

    # Nominal lead (minutes from now) → raw ensemble exceedance fraction.
    p_by_lead: dict[int, float]
    # (P25, P75) first-exceedance window, minutes from now; None when no
    # member predicts rain within the horizon.
    eta_window_min: tuple[float, float] | None
    n_members: int
    ensemble_ms: float
    # National ×4 product grids (plan §A1); None when ``national.enabled``
    # is off or their reduction failed (the home forecast is unaffected).
    # When national curves are loaded the ``p_rain`` grids are already
    # calibrated per lead (§B4) — the calibrated grid IS the served grid.
    national: NationalProducts | None = None
    # Wall time of the ``national_products`` reduction; the artifact-write
    # share of ``diagnostics.national_ms`` is added later in the cycle.
    national_ms: float = 0.0
    # Home leads whose ``p_by_lead`` fraction went through a national curve
    # (§B4). None when no national curves are loaded (raw pre-B4 path);
    # possibly-empty tuple when curves are loaded but don't cover a lead.
    calibrated_leads: tuple[int, ...] | None = None
    # Per-point reads of the national grids for the post-processing
    # features (H-P). None when the cycle serves no points, or when the
    # national reduction produced nothing to read.
    points: PointProducts | None = None


class NationalSnapshot(tuple):
    """What ``CycleEngine.national_latest`` publishes: the cycle's national
    products, their radar timestamp, the observed-rain grid, and the
    deterministic forecast series with the instant it was generated.

    Deliberately a **2-tuple subclass** rather than a many-field
    dataclass. ``national_latest`` has pinned readers — ``/forecast``, the
    push service, the push subscribe route and three test modules all do
    ``products, radar_ts = engine.national_latest`` — and every field past
    the pair is additive here in the same sense a manifest key is additive:
    the unpacking and indexing that existed keep working untouched, while
    readers that want a new field reach it by name (or, defensively,
    ``getattr(latest, "observed_mm_h", None)``, which also tolerates a
    plain tuple).

    ``forecast_mm_h`` maps lead minutes → the deterministic advected rain
    rate on the product grid, lead 0 being the field advected to
    ``generated_at_utc`` — the point series a "raining here now" readout
    must come from, since the observation is 14-24 min old.

    ``rain_mm_h`` is the newest composite's NATIVE rain field and
    ``pixel_km`` its pixel size: what "is it raining at this place" is read
    from wherever the exact place is known
    (:func:`~dmi_nowcast_sidecar.national_sample.sample_point`). Held by
    reference and never written to — ~14 MB for the life of the snapshot.

    Swapped as one object so a reader on another thread can never see a
    products grid from one cycle paired with an observation from the next.
    """

    def __new__(
        cls,
        products: NationalProducts,
        radar_ts_utc: datetime,
        observed_mm_h: np.ndarray | None = None,
        forecast_mm_h: dict[int, np.ndarray] | None = None,
        generated_at_utc: datetime | None = None,
        rain_mm_h: np.ndarray | None = None,
        pixel_km: float | None = None,
    ) -> "NationalSnapshot":
        self = super().__new__(cls, (products, radar_ts_utc))
        # tuple subclasses can't carry __slots__, so these land in __dict__.
        self.observed_mm_h = observed_mm_h
        self.forecast_mm_h = forecast_mm_h
        self.generated_at_utc = generated_at_utc
        self.rain_mm_h = rain_mm_h
        self.pixel_km = pixel_km
        return self

    @property
    def products(self) -> NationalProducts:
        return self[0]

    @property
    def radar_ts_utc(self) -> datetime:
        return self[1]


@dataclass
class CycleResult:
    """Outcome of one cycle. ``state`` is None when the cycle failed
    before it could produce a meaningful state object."""
    state: State | None
    error: str | None = None
    diagnostics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# The neighbour-gauge feature block, live (v2, S1)
# ---------------------------------------------------------------------------


def row_bulk_motion(
    grid_features: Mapping[str, np.ndarray],
) -> tuple[float, float]:
    """``(bulk_kmh, bulk_dir_deg)`` AS THE STORED ROW CARRIES THEM.

    Not a second derivation from ``bulk_vy`` / ``bulk_vx``: the two numbers
    are taken out of the very arrays
    :func:`~dmi_nowcast_core.postprocess.station_features` produced, which
    are the arrays ``feature_row`` writes into the parquet. They are
    ``float32`` there and the decision schema stores them as ``float32``
    (``postprocess.feature_schema`` types every numeric feature column that
    way), so reading element zero of a float32 array reproduces exactly the
    number the offline builder read back out of a training file — the frame
    the ``ng_*`` columns were trained in is bit-for-bit the frame they are
    served in.

    Constant across points by construction (``np.full(n, ...)``), so
    element zero is the cycle's value; NaN when the cycle had no point.
    """
    def first(name: str) -> float:
        values = grid_features.get(name)
        if values is None or len(values) == 0:
            return float("nan")
        return float(np.float32(values[0]))

    return first("bulk_kmh"), first("bulk_dir_deg")


def neighbour_features(
    read: GaugeCycleRead,
    keys: Sequence[tuple[float, float]],
    *,
    now_utc: datetime,
    bulk_kmh: float,
    bulk_dir_deg: float,
    lag_min: float,
) -> dict[str, np.ndarray]:
    """The cycle's ``ng_*`` block: one core call for the whole point list.

    The same producer, the same arguments and the same leave-self-out rule
    the offline builder uses
    (``scripts/add_neighbour_gauge_features.py``) — a point's own gauge is
    excluded by id where the catalogue names one for it, and by the
    :data:`~dmi_nowcast_core.postprocess.NG_SELF_KM` radius where it does
    not. ``points`` are the served coordinates themselves, so a
    subscriber's address is placed in the motion frame exactly as a
    training row's station was.
    """
    return core_postprocess.neighbour_gauge_features(
        [(float(lat), float(lon)) for lat, lon in keys],
        read.table,
        read.coords,
        now_utc=now_utc,
        bulk_kmh=bulk_kmh,
        bulk_dir_deg=bulk_dir_deg,
        lag_min=float(lag_min),
        exclude_self=read.station_ids(keys),
    )


def neighbour_counts(
    grid_features: Mapping[str, np.ndarray],
) -> dict[str, int]:
    """Per-cycle non-null counts for the three columns that carry the block.

    The standing rule for an additive feature family: every cycle says out
    loud how many of its points actually got a number, because a block that
    silently stopped being computed looks exactly like a block that is
    legitimately null. Three columns answer three different questions —
    ``ng_frame_ok`` whether there was a motion frame to place neighbours
    in, ``ng_near_km`` whether there was a neighbour at all (pure
    geometry, so it should be ~every point), ``ng_upwet_tau_min`` whether
    one of them is upstream AND wet (weather, so it should be few).
    """
    def finite(name: str) -> int:
        values = grid_features.get(name)
        if values is None:
            return 0
        return int(np.isfinite(np.asarray(values, dtype=np.float64)).sum())

    flag = grid_features.get("ng_frame_ok")
    return {
        "ng_frame_ok": (
            0 if flag is None
            else int((np.asarray(flag, dtype=np.float64) > 0.5).sum())
        ),
        "ng_near_km": finite("ng_near_km"),
        "ng_upwet_tau_min": finite("ng_upwet_tau_min"),
    }


class CycleEngine:
    """Long-lived object that owns cross-cycle state.

    One instance per sidecar process. Methods are mostly async-safe (or
    are explicitly meant to run in a worker thread).

    The cycle's compute is the heaviest transient in the process — parse,
    dense flow, a STEPS ensemble, the national reduction — so it runs on
    the dedicated ``"cycle"`` worker rather than the shared default
    executor. :mod:`dmi_nowcast_sidecar.workers` has the measurements;
    the short version is that a multi-gigabyte transient costs that much
    RSS for every thread it has ever run on, and pinning it to one keeps
    the bill to one.
    """

    def __init__(
        self,
        config: Config,
        *,
        client: AsyncDMIClient | None = None,
        store: StateStore | None = None,
    ) -> None:
        self.config = config
        self._client = client or AsyncDMIClient(
            base_url=config.dmi.base_url,
            timeout_s=30.0,
        )
        self._store = store or StateStore(config.storage.data_dir)
        # Cross-cycle state. The detection threshold + statistic are configurable
        # (default p90 @ 0.5 mm/h) so a single faint column-max pixel can't trip a
        # false "raining"/"rain incoming"; off-threshold is 60 % of on.
        self._rain_threshold = config.forecast.rain_threshold_mm_h
        self._raining_now = RainingNow(
            RainingNowConfig(
                detection_threshold_mm_h=self._rain_threshold,
                hysteresis_offset_mm_h=round(self._rain_threshold * 0.4, 3),
            ),
        )
        # rain_incoming requires two consecutive cycles with predicted rain.
        # Plan §6.4 / §14.
        self._rain_incoming_streak: int = 0
        # No-new-frame fast path (website Phase B plan, addendum
        # 2026-08-29): fullRange frames land every ~10 min while the cycle
        # polls every 5, so about half the cycles re-fetch the exact frame
        # set they already computed. ``_last_frame_ts`` is the newest
        # frame's radar timestamp from the last full compute;
        # ``_last_state`` the state it produced. When the newest fetched
        # frame matches, the cycle re-emits that state with refreshed
        # clock fields instead of recomputing — critically WITHOUT
        # advancing the rain_incoming streak or stepping the raining_now
        # hysteresis (both count radar observations, not poll firings).
        self._last_frame_ts: datetime | None = None
        self._last_state: State | None = None
        # Motion diagnostics of the last full compute, folded into the
        # ``cycle_ok`` log line (H-F, 2026-09-08). Scalars only — never a
        # grid — so a re-emitted state carries no stale array. Empty until
        # the first full cycle, and deliberately NOT cleared by the
        # no-new-frame fast path: that path re-emits the same state, so the
        # same motion numbers still describe it.
        self._last_motion_diag: dict[str, Any] = {}
        # Geo cached after first composite (projection rarely changes).
        self._geo: CompositeGeo | None = None
        # Calibration curves loaded once. ``_curves`` are the legacy
        # home-point curves feeding the binary ``p_calibrated`` field (the
        # HA contract, untouched); ``_national_curves`` are the pooled
        # national curves (§B4) applied to the ensemble ``p_ensemble``
        # fractions and the national ``p_rain`` grids.
        self._curves: dict[int, IsotonicCalibrator] = {}
        self._calibration_metadata: dict | None = None
        self._national_curves: dict[int, IsotonicCalibrator] = {}
        self._national_calibration_metadata: dict | None = None
        self._national_fitted_at: datetime | None = None
        # (mtime_ns, size) of the national curve file as loaded. The
        # sync task (F4) can replace that file under a running process;
        # comparing the stamp at the start of each cycle is how a new
        # fit takes effect without a restart.
        self._national_curves_stamp: tuple[int, int] | None = None
        self._national_curves_dirty = False
        self._reload_calibration()
        # Working cache for downloaded HDF5 files — short-lived, LRU-evicted
        # after each cycle to keep disk under ``working_cache_max_bytes``.
        self._cache_dir = config.storage.data_dir / "composites"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._working_cache = DiskCache(
            CacheConfig(
                root=self._cache_dir,
                max_bytes=config.storage.working_cache_max_bytes,
            ),
        )
        # Persistent corpus archive (Phase A). When ``corpus_dir`` is set,
        # every successful download is also copied into the corpus's
        # ``composites/YYYY/MM/`` tree. The archive is bind-mounted from the
        # host so it survives ``docker compose down -v``.
        self._corpus: CorpusArchiver | None = None
        if config.storage.corpus_dir is not None:
            try:
                self._corpus = CorpusArchiver(config.storage.corpus_dir)
            except OSError as exc:
                _log.warning(
                    "corpus_init_failed",
                    corpus_dir=str(config.storage.corpus_dir),
                    error=str(exc),
                )
        # Frames directory served by /frames/*.png.
        self._frames_dir = config.storage.data_dir / "frames"
        self._frames_dir.mkdir(parents=True, exist_ok=True)
        # National artifacts directory served by /nowcast/* (plan §A2/§A3).
        self._national_dir = config.storage.data_dir / "nowcast"
        self._national_dir.mkdir(parents=True, exist_ok=True)
        # Latest national products + their radar timestamp + the observed
        # rain grid, held in memory for the /forecast point lookup (plan
        # §A3) and the push decision engine. Swapped as one object so
        # readers on other threads never see a torn set.
        self._national_latest: NationalSnapshot | None = None
        # Gauge-trained post-processing (Phase H, H-P). The model is read
        # from the served file and hot-reloaded on an mtime change, like
        # the national curves and the push threshold table; the per-cycle
        # answer is published as one immutable object beside the national
        # products so a reader on another thread can never pair one
        # frame's features with another frame's probabilities.
        #
        # ``_point_sources`` are the things that ask to be scored: the
        # push store's subscriptions and the gauge scoreboard's stations,
        # registered by ``app.create_app``. Callables rather than a list,
        # because both move between cycles. Home is always in, so the
        # cycle has at least one point to answer for.
        self._postprocess = PostprocessTable(resolved_postprocess_path(config))
        #: S11: the push-only onset-target model, scored on the same rows.
        #: Feeds ``CyclePostprocess.p_onset`` and nothing the site shows.
        self._onset_postprocess = PostprocessTable(
            resolved_onset_model_path(config),
            target=core_postprocess.TARGET_ONSET,
        )
        #: v2/F1: the gauge archive behind the ``g_*`` feature block, or
        #: None on a deployment that has no corpus volume or no station
        #: catalogue to resolve a point against. One store read per cycle,
        #: inside the worker; see :mod:`dmi_nowcast_sidecar.gauge_history`.
        self._gauge_history = build_gauge_history(config)
        self._point_sources: list[tuple[str, Any]] = []
        self._postprocess_latest: CyclePostprocess | None = None
        #: The grids behind that answer, kept only while a model is loaded
        #: so a point the cycle never heard of can still be scored (see
        #: :class:`~dmi_nowcast_sidecar.push.postprocess.PostprocessContext`).
        self._postprocess_context: PostprocessContext | None = None
        #: On-demand rows answered from a context missing a feature family
        #: (review R4a); reported and reset in each ``postprocess_cycle``.
        self._pp_incomplete_served = 0
        #: ``(lat, lon)`` → km to the nearest radar. A property of the
        #: point, not of the cycle, and the cycle asks for it once per
        #: point per frame.
        self._radar_km: dict[tuple[float, float], float] = {}
        # Basemap dir + cached image; lazy-loaded on first cycle.
        self._basemap_dir = config.storage.data_dir / "basemap"
        self._basemap_dir.mkdir(parents=True, exist_ok=True)
        self._basemap: Any | None = None
        self._basemap_attempted: bool = False
        # Previous-cycle disc max for intensity volatility.
        self._prev_disc_max: float | None = None
        # Rolling buffer of Blitzortung strikes pushed by HA (lightning ETA),
        # with optional append-only persistence for backtesting/calibration.
        self._strike_archive: StrikeArchive | None = None
        if config.lightning.archive_enabled:
            try:
                self._strike_archive = StrikeArchive(config.lightning.archive_dir)
            except OSError as exc:
                _log.warning(
                    "strike_archive_init_failed",
                    archive_dir=str(config.lightning.archive_dir),
                    error=str(exc),
                )
        self._lightning = LightningTracker(config.lightning, archive=self._strike_archive)
        # Cross-cycle EMA smoothing state for the lightning ETA, per target.
        self._eta_smoother = EtaSmoother(config.lightning)

    @property
    def store(self) -> StateStore:
        return self._store

    @property
    def lightning(self) -> LightningTracker:
        return self._lightning

    @property
    def eta_smoother(self) -> EtaSmoother:
        return self._eta_smoother

    @property
    def strike_archive(self) -> StrikeArchive | None:
        return self._strike_archive

    @property
    def geo(self) -> CompositeGeo | None:
        """Cached projection from the latest composite (None before first cycle)."""
        return self._geo

    @property
    def postprocess(self) -> PostprocessTable:
        """The fitted post-processing model this process reads (H-P).

        Shared with ``/api/push/options`` and with the sync task's reload
        nudge, so what the panel reports and what the cycle scored with
        can never drift apart.
        """
        return self._postprocess

    @property
    def onset_postprocess(self) -> PostprocessTable:
        """The push-only onset model table (S11); the sync task nudges it."""
        return self._onset_postprocess

    @property
    def postprocess_latest(self) -> CyclePostprocess | None:
        """The last cycle's post-processing answer, or None.

        Swapped as one object; a reader checks ``radar_ts_utc`` before
        trusting it, exactly as it does for ``national_latest``.
        """
        return self._postprocess_latest

    @property
    def postprocess_context(self) -> PostprocessContext | None:
        """The grids the last cycle's post-processing answer was read off.

        ``None`` before the first cycle, and on any deployment with no
        model loaded — the arrays are only worth holding where something
        can score against them.
        """
        return self._postprocess_context

    def postprocess_point(self, lat: float, lon: float) -> PointPostprocess | None:
        """The gauge-trained model's probability at ONE point, or ``None``.

        Two paths to the same number, and the order matters:

        1. the point is one this cycle already scored — home, a
           subscription, a gauge-eval station — so the answer is read
           straight out of :class:`CyclePostprocess`. A subscriber looking
           at the panel then sees the very number their notification was
           decided on, not a recomputation of it;
        2. otherwise the feature row is assembled on demand off the
           cycle's retained grids, through the same two core functions the
           cycle uses for its whole point list.

        ``None`` means "no model spoke here" and the caller serves the
        curve-calibrated probability, exactly as the push path does: no
        model loaded, no cycle yet, a snapshot and a post-processing
        object belonging to different frames, a point off the product
        grid, or a row the model could not score.

        Never raises. Runs on the event loop with the rest of
        ``/forecast``'s arithmetic: the on-demand path is a 5 km disc and
        a 40 km corridor gather around one pixel plus a one-row design.

        The distance-to-radar lookup deliberately does NOT go through the
        cycle's memo (``_station_radar_km``): that dict is keyed by point
        and this endpoint takes its coordinates from the public internet,
        so memoising here would be an unbounded map a visitor can grow.
        """
        table = self._postprocess
        if not table.active:
            return None
        snapshot = self._national_latest
        if snapshot is None:
            return None
        products, radar_ts = snapshot[0], snapshot[1]
        latest = self._postprocess_latest
        if (
            latest is not None
            and latest.active
            and latest.radar_ts_utc == radar_ts
        ):
            index = latest.index_of(lat, lon)
            if index is not None:
                return PointPostprocess(
                    p_post={
                        int(lead): values[index]
                        for lead, values in sorted(latest.p_post.items())
                    },
                    fitted_at_utc=latest.fitted_at_utc,
                    reused=True,
                    truth=latest.truth,
                )
        context = self._postprocess_context
        geo = self._geo
        if context is None or geo is None or context.radar_ts_utc != radar_ts:
            return None
        try:
            idx = geo.lonlat_to_grid(lon, lat)
            pixel = product_pixel_of(products, idx.row, idx.col)
            if pixel is None:
                return None
            row, col = pixel
            raw = {
                int(lead): finite_or_none(grid[row, col])
                for lead, grid in context.raw_fraction_grids.items()
                if grid.shape == products.eta_min.shape
            }
            shared = {
                # The context's field is this frame's: checked above.
                "observed_mm_h": observed_at(
                    context.rain_mm_h, context.pixel_km, [idx],
                )[0],
                "eta_min": finite_or_none(products.eta_min[row, col]),
                "intensity_mm_h": finite_or_none(
                    products.intensity_mm_h[row, col],
                ),
            }
            if context.missing_families():
                self._pp_incomplete_served += 1
            scored, _features = score_point(
                table, context,
                row=idx.row, col=idx.col,
                product_pixel=(int(row), int(col)),
                raw_fractions=raw,
                shared=shared,
                station_radar_km=nearest_radar_km(float(lat), float(lon)),
                # The neighbour block is geometry plus the gauge archive,
                # so it wants the place and not the pixel.
                lat=float(lat), lon=float(lon),
            )
        except Exception as exc:  # noqa: BLE001 — a scoring failure costs the
            # post-processed number for one request, never the response:
            # ``/forecast`` still serves the curve-calibrated probability.
            _log.warning("postprocess_point_failed", error=str(exc))
            return None
        if not scored:
            return None
        return PointPostprocess(
            p_post=scored, fitted_at_utc=table.fitted_at_utc, reused=False,
            truth=table.truth_kind,
        )

    def add_point_source(self, name: str, provider: Any) -> None:
        """Register a supplier of points the cycle should score (H-P).

        ``provider()`` returns an iterable of ``(lat, lon)`` and is called
        once per full cycle, inside the cycle worker — so it may block,
        and it must not raise anything the cycle cannot survive (it is
        called under a guard that logs and skips the source).

        Coordinates only, deliberately: the cycle computes features for a
        set of *places* and has no business learning whose they are. A
        push endpoint is a bearer capability that never leaves the store.
        """
        self._point_sources.append((str(name), provider))

    @property
    def national_latest(self) -> NationalSnapshot | None:
        """Latest national products + radar timestamp + observed grid (§A3).

        None until the first successful ensemble cycle with national
        products enabled. The /forecast endpoint and the push decision
        engine sample these grids. Unpacks as the ``(products, radar_ts)``
        pair it has always been; the observed grid is the named
        ``observed_mm_h`` attribute (see :class:`NationalSnapshot`)."""
        return self._national_latest

    @property
    def national_curve_leads(self) -> frozenset[int]:
        """Leads covered by the loaded national calibration curves (§B4).

        Curves load at init and are re-read only at the START of a cycle,
        when the file on disk has changed (Phase F, F4: the public
        instance's ``sync`` task drops a freshly-fitted file in). That is
        the one instant a swap is safe, so the products held in
        ``national_latest`` were still calibrated with exactly the curves
        this set names — /forecast derives its
        truthful ``calibrated`` flag from this set."""
        return frozenset(self._national_curves)

    @property
    def national_calibration_fitted_at(self) -> datetime | None:
        """``fitted_at`` of the loaded national curve file; None without one."""
        return self._national_fitted_at

    @property
    def basemap(self) -> Any | None:
        """Cached OSM basemap PIL image for the home crop (None if unavailable)."""
        return self._basemap

    async def aclose(self) -> None:
        await self._client.close()

    def _reload_calibration(self) -> None:
        """Load both curve files (legacy home + national pooled, §B4).

        Called once at init; calibrate.sh's restart-to-pick-up flow covers
        both files. Each file degrades independently: missing/corrupt →
        empty dict → that path serves raw values, exactly as before.
        """
        self._reload_legacy_curves()
        self._reload_national_curves()

    def _reload_legacy_curves(self) -> None:
        path = self.config.calibration.curves_path
        if not path.exists():
            self._curves = {}
            self._calibration_metadata = None
            _log.info("calibration_curves_missing", path=str(path))
            return
        try:
            self._curves = load_calibration_curves(path)
            raw = json.loads(path.read_text())
            self._calibration_metadata = raw.get("metadata") or None
            _log.info(
                "calibration_curves_loaded",
                n_leads=len(self._curves),
                fitted_at=(self._calibration_metadata or {}).get("fitted_at"),
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning("calibration_load_failed", error=str(exc))
            self._curves = {}
            self._calibration_metadata = None

    def _reload_national_curves(self) -> None:
        """National pooled curves (§B4) — same file format as the legacy
        curves, loaded via the same :func:`load_calibration_curves`.
        Missing/corrupt file → empty dict → everything behaves exactly as
        today (``calibrated: false``, raw fractions)."""
        path = self.config.calibration.national_curves_path
        self._national_curves_stamp = _file_stamp(path)
        self._national_curves_dirty = False
        if not path.exists():
            self._national_curves = {}
            self._national_calibration_metadata = None
            self._national_fitted_at = None
            _log.info("national_curves_missing", path=str(path))
            return
        try:
            self._national_curves = load_calibration_curves(path)
            raw = json.loads(path.read_text())
            self._national_calibration_metadata = raw.get("metadata") or None
            self._national_fitted_at = _parse_iso(
                (self._national_calibration_metadata or {}).get("fitted_at"),
            )
            _log.info(
                "national_curves_loaded",
                n_leads=len(self._national_curves),
                fitted_at=(self._national_calibration_metadata or {}).get("fitted_at"),
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning("national_curves_load_failed", error=str(exc))
            self._national_curves = {}
            self._national_calibration_metadata = None
            self._national_fitted_at = None

    def note_curves_changed(self) -> None:
        """Ask for a curve re-read at the start of the next cycle.

        Called by the ``sync`` task after it writes a freshly-fitted
        national curve file (Phase F, F4). It only sets a flag: swapping
        the curves mid-cycle would leave ``national_latest`` calibrated
        with one set of curves and ``national_curve_leads`` describing
        another, which is exactly the kind of quiet inconsistency
        /forecast's ``calibrated`` flag exists to prevent.
        """
        self._national_curves_dirty = True

    def _reload_national_curves_if_changed(self) -> None:
        """Re-read the national curves when the file on disk moved.

        Cheap: a ``stat`` on every cycle, a JSON parse only when the
        (mtime, size) pair changed or ``note_curves_changed`` asked for
        one. Without this the private instance's monthly fit reaches the
        public instance only on the next restart.
        """
        path = self.config.calibration.national_curves_path
        stamp = _file_stamp(path)
        if not self._national_curves_dirty and stamp == self._national_curves_stamp:
            return
        _log.info(
            "national_curves_changed_on_disk",
            path=str(path),
            was=self._national_curves_stamp,
            now=stamp,
        )
        self._reload_national_curves()

    @property
    def newest_frame_ts(self) -> datetime | None:
        """Image time of the newest radar image computed (None before one)."""
        return self._last_frame_ts

    async def run_cycle(self) -> CycleResult:
        """Execute one cycle. Network in this coroutine; compute in a thread."""
        t0 = time.perf_counter()
        fetch_ms = compute_ms = 0.0
        # The start of a cycle is the one safe moment to swap the national
        # curves: everything this cycle publishes is calibrated with what
        # is loaded now, so the pair (products, curve leads) stays honest.
        self._reload_national_curves_if_changed()
        try:
            t_fetch = time.perf_counter()
            paths = await self._fetch_latest_frames()
            fetch_ms = (time.perf_counter() - t_fetch) * 1000
            if len(paths) < 2:
                raise RuntimeError(f"not enough frames available (got {len(paths)})")

            t_compute = time.perf_counter()
            state = await run_in_pool("cycle", self._compute_sync, paths, fetch_ms)
            compute_ms = (time.perf_counter() - t_compute) * 1000

            cycle_ms = (time.perf_counter() - t0) * 1000
            # Patch in the cycle_ms now that we know it (the compute fn only
            # had fetch_ms + its own compute_ms; cycle_ms is the total).
            state = state.model_copy(
                update={
                    "diagnostics": state.diagnostics.model_copy(
                        update={"cycle_ms": cycle_ms},
                    )
                }
            )
            # fsync + two renames: off the event loop.
            await asyncio.to_thread(self._store.write, state)
            _log.info(
                "cycle_ok",
                cycle_ms=round(cycle_ms, 1),
                fetch_ms=round(fetch_ms, 1),
                compute_ms=round(compute_ms, 1),
                raining=state.now.raining,
                rain_incoming=state.forecast.rain_incoming,
                eta_minutes=state.forecast.eta_minutes,
                # H-F: which completion ran, how much of the echo the
                # estimator stalled on, how much of that survived into the
                # advected field, and the bulk vector it relaxed toward.
                **self._last_motion_diag,
            )
            return CycleResult(
                state=state,
                diagnostics={
                    "cycle_ms": cycle_ms,
                    "fetch_ms": fetch_ms,
                    "compute_ms": compute_ms,
                },
            )
        except Exception as exc:  # noqa: BLE001
            cycle_ms = (time.perf_counter() - t0) * 1000
            _log.exception("cycle_failed", error=str(exc), cycle_ms=round(cycle_ms, 1))
            return CycleResult(
                state=None,
                error=str(exc),
                diagnostics={
                    "cycle_ms": cycle_ms,
                    "fetch_ms": fetch_ms,
                    "compute_ms": compute_ms,
                },
            )

    async def _fetch_latest_frames(self) -> list[Path]:
        """Download the last 4 fullRange composites into the working cache,
        archive each into the persistent corpus, then LRU-evict the cache.

        The ``scan_type`` filter (``config.dmi.scan_type``, decided
        fullRange-only — Phase B addendum) is applied server-side, so the
        4 frames kept are consecutive fullRange composites spanning ~30
        min at the 10-min fullRange cadence — never mixed with the
        interleaved doppler product.
        """
        features = await self._client.list_latest(
            limit=6, scan_type=self.config.dmi.scan_type,
        )
        if not features:
            return []
        # Keep the most recent 4 frames; need at least 2 for motion, more
        # gives STEPS room to estimate ARI parameters in Phase B+.
        features_sorted: list[RadarFeature] = sorted(features, key=lambda f: f.datetime_utc)
        latest = features_sorted[-4:]
        paths: list[Path] = []
        for feat in latest:
            fresh = not (self._cache_dir / feat.filename).exists()
            try:
                path = await self._client.download(feat, self._cache_dir)
            except Exception as exc:  # noqa: BLE001
                _log.warning("download_failed", filename=feat.filename, error=str(exc))
                continue
            # A frame that arrived this cycle is parsed once before it is
            # archived: a truncated or corrupt payload must neither enter
            # the corpus nor sit in the working cache, where ``download``
            # would hand the same bad file back every cycle. Frames already
            # cached passed this check when they arrived (and
            # ``_parse_frames`` drops any that go bad later).
            if fresh and not await asyncio.to_thread(self._frame_readable, path):
                continue
            paths.append(path)
            if self._corpus is not None:
                try:
                    res = await asyncio.to_thread(self._corpus.archive, path)
                    if res.archived:
                        _log.debug("corpus_archived", filename=path.name)
                except Exception as exc:  # noqa: BLE001
                    _log.warning("corpus_archive_failed", filename=path.name, error=str(exc))
        # Evict the LRU tail of the working cache so disk stays bounded.
        # The corpus owns the long-term record; the cache only needs the
        # last few hours of frames.
        try:
            evicted_files, evicted_bytes = await asyncio.to_thread(self._working_cache.evict)
            if evicted_files:
                _log.info(
                    "cache_evicted",
                    files=evicted_files,
                    bytes=evicted_bytes,
                )
        except Exception as exc:  # noqa: BLE001
            _log.warning("cache_evict_failed", error=str(exc))
        return paths

    def _frame_readable(self, path: Path) -> bool:
        """Parse ``path``; on failure drop it from the working cache and
        return False. Blocking — call via ``asyncio.to_thread``."""
        try:
            parse_composite(path)
        except Exception as exc:  # noqa: BLE001
            self._drop_corrupt_frame(path, exc)
            return False
        return True

    def _drop_corrupt_frame(self, path: Path, exc: BaseException) -> None:
        """Log a frame that failed to parse and delete it — but only from
        the service's own working cache. A path anywhere else (the corpus,
        a test fixture, a replay's input) is never deleted: this service
        does not own it. The file is gone after this, so the warning is
        logged once per bad download rather than once per cycle."""
        deleted = False
        try:
            if path.resolve().parent == self._cache_dir.resolve():
                path.unlink(missing_ok=True)
                deleted = True
        except OSError as unlink_exc:  # noqa: BLE001
            _log.warning("frame_delete_failed", path=str(path), error=str(unlink_exc))
        _log.warning(
            "frame_unreadable",
            filename=path.name,
            deleted=deleted,
            error=f"{type(exc).__name__}: {exc}",
        )

    def _parse_frames(self, paths: list[Path]) -> list[RadarComposite]:
        """Parse each frame on its own: one corrupt file costs that frame,
        not the cycle. Sorted oldest → newest. Raises when fewer than two
        readable frames remain (motion needs a pair)."""
        composites: list[RadarComposite] = []
        for p in paths:
            try:
                composites.append(parse_composite(p))
            except Exception as exc:  # noqa: BLE001
                self._drop_corrupt_frame(p, exc)
        if len(composites) < 2:
            raise RuntimeError(
                f"not enough readable frames (got {len(composites)} of {len(paths)})"
            )
        composites.sort(key=lambda c: c.timestamp_utc)
        return composites

    def _compute_sync(self, paths: list[Path], fetch_ms: float) -> State:
        """Blocking compute path — call from inside the ``"cycle"`` worker."""
        t_compute = time.perf_counter()

        composites: list[RadarComposite] = self._parse_frames(paths)
        composite_now = composites[-1]
        composite_prev = composites[-2]

        # No-new-frame fast path (Phase B addendum): with fullRange frames
        # every ~10 min and the cycle polling every 5, roughly every other
        # cycle sees the exact frame set it already computed. Recomputing
        # would double-count one radar observation in the rain_incoming
        # two-cycle persistence and the raining_now hysteresis (and burn a
        # STEPS run for nothing), so re-emit the previous good state with
        # refreshed clock fields instead. Nothing below this line runs.
        if (
            self._last_state is not None
            and self._last_frame_ts == composite_now.timestamp_utc
        ):
            return self._emit_unchanged_state(self._last_state, fetch_ms)

        if self._geo is None or self._geo.composite.projection != composite_now.projection:
            self._geo = CompositeGeo(composite_now)
        geo = self._geo

        # Rain fields.
        rain_now = dbz_to_rain_rate(
            composite_now.reflectivity_dbz,
            zr_a=composite_now.zr_a, zr_b=composite_now.zr_b,
        )
        rain_prev = dbz_to_rain_rate(
            composite_prev.reflectivity_dbz,
            zr_a=composite_prev.zr_a, zr_b=composite_prev.zr_b,
        )

        lon = self.config.home.lon
        lat = self.config.home.lat
        radius_m = self.config.home.radius_km * 1000.0

        stats_now = sample_disc(rain_now, geo, lon, lat, radius_m=radius_m)
        stats_prev = sample_disc(rain_prev, geo, lon, lat, radius_m=radius_m)

        # raining_now state machine (cross-cycle), keyed on the configured disc
        # statistic (default p90) so one hot clutter/virga pixel can't trip it.
        stat = self.config.forecast.detection_stat
        rn_result = self._raining_now.update(getattr(stats_now, f"{stat}_mm_h"))

        # Motion field. ``dt_min`` is the measured inter-frame spacing —
        # ~10 min on the fullRange-only feed — and doubles as the STEPS
        # timestep downstream (Phase B addendum: timestep follows frame
        # spacing). Degenerate spacing falls back to the nominal cadence.
        dt_min = (composite_now.timestamp_utc - composite_prev.timestamp_utc).total_seconds() / 60.0
        if dt_min <= 0:
            dt_min = _EXPECTED_FRAME_INTERVAL_MIN
        method_used: str = self.config.forecast.method
        # H4 (2026-09-13): WHICH estimator. ``production`` is the Farnebäck
        # path below, with its mean-motion fallback; any other registry name
        # (``forecast.flow_variant``) owns the estimate itself, so nothing is
        # pre-computed and ``flow=`` must not be passed. Runs in this
        # executor thread, where the flow has always been computed — never on
        # the event loop.
        flow_variant: str = self.config.forecast.flow_variant
        t_flow = time.perf_counter()
        raw_flow: tuple[np.ndarray, np.ndarray] | None = None
        try:
            if self.config.forecast.method == "mean-motion":
                raise DenseFlowUnavailable("forced via config")
            if flow_variant == DEFAULT_FLOW_VARIANT:
                raw_flow = dense_flow(
                    composite_prev.reflectivity_dbz,
                    composite_now.reflectivity_dbz,
                )
        except DenseFlowUnavailable:
            method_used = "mean-motion"
            # A uniform phase-correlation shift is nobody's candidate field,
            # so the cycle falls all the way back to the production path
            # rather than serving a fallback under a variant's name.
            flow_variant = DEFAULT_FLOW_VARIANT
            dy, dx = phase_correlation_shift(rain_prev, rain_now)
            shape = rain_now.shape
            raw_flow = (
                np.full(shape, dy, dtype=np.float32),
                np.full(shape, dx, dtype=np.float32),
            )

        # Estimate → complete → sanitise, through the ONE entry point the
        # corpus builder and the warning replay also call. Completion runs
        # ahead of the clip so BOTH consumers get the completed field: the
        # deterministic overlay advection here, and the STEPS velocity
        # (``_run_steps_ensemble`` downsamples this same array).
        #
        # ``flow_completion`` (config, default ``confidence``) is the H-F
        # hotfix: without it the Farnebäck stall inside broad echo survives
        # into the advection and into STEPS. See
        # ``dense_flow.complete_flow`` and
        # ``archive/flow_stall_20260908/README.md``.
        #
        # Under a non-default ``flow_variant`` the registry entry applies the
        # same completion with these same values — ``ForecastConfig`` refuses
        # any combination where it could not — so the call is one call either
        # way and the served field is bit-for-bit the one Layer A screened.
        pixel_km = float(composite_now.xscale_m) / 1000.0
        motion = estimate_motion(
            composite_prev.reflectivity_dbz,
            composite_now.reflectivity_dbz,
            rain_now,
            pixel_km=pixel_km,
            dt_min=dt_min,
            support_threshold_mm_h=self._rain_threshold,
            completion=self.config.forecast.flow_completion,
            confidence_window_px=self.config.forecast.flow_confidence_window_px,
            confidence_percentile=self.config.forecast.flow_confidence_percentile,
            texture_percentile=self.config.forecast.flow_texture_percentile,
            max_px_per_frame=_MAX_PX_PER_FRAME,
            flow=raw_flow,
            flow_variant=flow_variant,
        )
        flow_ms = (time.perf_counter() - t_flow) * 1000
        del raw_flow
        vy, vx = motion.vy, motion.vx
        # Cycle diagnostics, logged with ``cycle_ok`` and (the variant and
        # the raw stalled share) served in ``state.motion``. ``flow_ms`` is
        # the WHOLE estimate→complete→sanitise sequence, not just the
        # estimator — on one native-grid pair it measured 2.0 s under
        # ``production`` and 5.6 s under ``lucaskanade``, the ~3.5 s
        # difference being the LK estimate itself. It is the number to watch
        # if a variant is ever left on by accident.
        self._last_motion_diag = {
            "flow_variant": flow_variant,
            "flow_completion": motion.completion,
            "flow_ms": round(flow_ms, 1),
            "stalled_share": round(motion.stalled_share, 3),
            "stalled_share_completed": round(motion.stalled_share_completed, 3),
            "bulk_kmh": round(
                math.hypot(motion.bulk_vy, motion.bulk_vx) * pixel_km * 60.0 / dt_min,
                1,
            ),
        }
        # Kept past ``del motion``: the served MotionBlock says which
        # estimator produced the arrows and the stall share it reports.
        motion_flow_variant = flow_variant
        motion_stalled_share = motion.stalled_share
        # Kept as scalars past ``del motion`` below: a feature row assembled
        # later in the cycle — or later still, for a point ``/forecast`` is
        # asked about — must read the same bulk motion the served rows did.
        motion_bulk_vy, motion_bulk_vx = motion.bulk_vy, motion.bulk_vx

        # H-P: the post-processing features, for every point this cycle
        # serves, off the SAME anchor field and the SAME completed flow
        # the ensemble is about to run on — no second motion estimate, no
        # second STEPS. Computed here, before the cascade, because the
        # MotionEstimate carries the bulk motion and the stall share the
        # features need and is dropped on the next line.
        #
        # The table itself is a few hundred rows of float32 and keeps no
        # reference to any grid; the transient inside ``station_features``
        # is the 40 km corridor gather, a few megabytes at the point
        # counts this service can reach.
        self._postprocess.maybe_reload()
        self._onset_postprocess.maybe_reload()
        pp_keys = self._serving_points()
        pp_native: list[Any] = []
        pp_grid: dict[str, np.ndarray] | None = None
        rain_prev20: np.ndarray | None = None
        if pp_keys:
            try:
                pp_native = [geo.lonlat_to_grid(lon, lat) for lat, lon in pp_keys]
                # v2/F2: the same point one and two frames back.
                # ``rain_prev`` is already in hand for the disc stats, and
                # each frame is converted with its OWN Z-R parameters —
                # the replay does the same, so the trend can never pick up
                # a coefficient change as a change in rain. The t-20 frame
                # exists only when the cycle has a full triple.
                rain_prev20 = (
                    dbz_to_rain_rate(
                        composites[-3].reflectivity_dbz,
                        zr_a=composites[-3].zr_a, zr_b=composites[-3].zr_b,
                    )
                    if len(composites) >= 3 else None
                )
                pp_grid = core_postprocess.station_features(
                    rain_now, vy, vx,
                    np.array([idx.row for idx in pp_native], dtype=np.float64),
                    np.array([idx.col for idx in pp_native], dtype=np.float64),
                    pixel_km=pixel_km,
                    dt_min=dt_min,
                    bulk_vy=motion.bulk_vy,
                    bulk_vx=motion.bulk_vx,
                    stalled_share=motion.stalled_share,
                    rain_prev10_mm_h=rain_prev,
                    rain_prev20_mm_h=rain_prev20,
                )
                # ~14 MB on the native grid, and STEPS below is the
                # cycle's memory high-water mark — so it is only carried
                # past this point where the on-demand ``/forecast`` path
                # can use it (review R4a: a model is loaded).
                if not self._postprocess.active:
                    rain_prev20 = None
            except Exception as exc:  # noqa: BLE001 — a feature failure costs
                # the post-processed probability for one cycle, never the
                # cycle: the engine falls back to the served curve.
                _log.warning("postprocess_features_failed", error=str(exc))
                pp_grid = None
                rain_prev20 = None

        # ``motion`` also holds the two RAW native grids (~14 MB each) that
        # only the stall diagnostic needed; the served arrows now show the
        # completed field. Drop them before STEPS, the cycle's memory
        # high-water mark.
        del motion

        # Disc-area mean motion (rain-weighted in 120 km window around home).
        disc_dy_per_min, disc_dx_per_min = _disc_motion(
            rain_now, vy, vx, geo, composite_now, lon, lat, dt_min,
        )
        pixel_scale_m = float(composite_now.xscale_m)
        disc_speed_kmh = math.hypot(disc_dy_per_min, disc_dx_per_min) * pixel_scale_m * 60.0 / 1000.0
        bearing_from = _bearing_from_deg(disc_dy_per_min, disc_dx_per_min)

        # Per-lead forecasts.
        per_lead: list[PerLeadEntry] = []
        peak_rate = 0.0
        peak_lead = 0
        eta_minutes: float | None = None
        frame_age_s = max(
            0.0,
            (datetime.now(timezone.utc) - composite_now.timestamp_utc).total_seconds(),
        )
        frame_age_min = frame_age_s / 60.0

        # STEPS ensemble on the sanitised native-resolution flow (plan §A0).
        # Any failure inside returns None and the cycle emits exactly the
        # deterministic-only state below.
        ensemble = self._run_steps_ensemble(
            composites, vy, vx, geo, frame_age_min=frame_age_min, dt_min=dt_min,
            points=pp_native if pp_grid is not None else None,
        )

        # Native-500 m advected fields double as the national overlay frames
        # (plan §A2); key 0 is the "now" frame. Collected only when there are
        # national products to write them alongside.
        collect_overlays = ensemble is not None and ensemble.national is not None
        overlay_fields: dict[int, np.ndarray] = {0: rain_now} if collect_overlays else {}

        # Project rain forward from radar-frame time, so "lead minutes from
        # now" must add back the frame age. ``leads_min`` is validated
        # ascending, so one integration pass serves every lead: the
        # trajectory is carried forward between leads rather than being
        # re-integrated from zero for each. The sub-stepped semi-Lagrangian
        # scheme costs far more than the old one-shot Euler back-step
        # (~7 s for 8 leads on the native 1728×1984 grid), and chaining
        # takes ~20 % off that.
        #
        # The series LEADS with the frame age alone: the field advected to
        # NOW, which is the clock a viewer is on. The newest composite is
        # 14-24 min old at any moment (10-min cadence + ~12 min DMI delay +
        # a cycle serving up to 10 min), so the observation cannot answer
        # "is it raining here now" and the first forecast lead is already
        # ten minutes past it. Horizons stay non-decreasing, chaining makes
        # the extra one near-free, and the per-lead pairing below is
        # unchanged: the lead-0 field is consumed off an explicit iterator
        # first, so lead i still pairs with the field for lead i.
        series_horizons = (
            [frame_age_min]
            + [lead + frame_age_min for lead in self.config.forecast.leads_min]
        )
        # The private loop render (below) wants the field at frame age +
        # 0, 5, …, 30 min. When this series' first horizons are EXACTLY
        # those (the shipped leads 5, 10, …, 30 make them so), the render
        # takes the fields from here instead of integrating the same
        # trajectory a second time — same field, same flow, same dt, same
        # horizon sequence, so bit-identical arrays. Any other lead set
        # leaves the render to advect for itself, as it always did.
        loop_horizons = loop_horizons_minutes(frame_age_min)
        render_fields: dict[int, np.ndarray] | None = (
            {}
            if not self.config.server.public_mode
            and series_horizons[:len(loop_horizons)] == loop_horizons
            else None
        )
        # ``advection_backend`` (review R4b): ``cv2`` is the same scheme on
        # cv2.remap, ~9x faster and within hundredths of a mm/h of
        # ``scipy``, which stays the config rollback.
        advected = iter(advect_field_series(
            rain_now, vy, vx,
            horizons_minutes=series_horizons,
            dt_minutes=dt_min,
            backend=self.config.forecast.advection_backend,
        ))
        forecast_now_field = next(advected)
        if render_fields is not None:
            render_fields[LOOP_FORECAST_LEADS_MIN[0]] = forecast_now_field
        for i, (lead, field) in enumerate(
            zip(self.config.forecast.leads_min, advected), start=1,
        ):
            if collect_overlays:
                overlay_fields[int(lead)] = field
            if render_fields is not None and i < len(LOOP_FORECAST_LEADS_MIN):
                render_fields[LOOP_FORECAST_LEADS_MIN[i]] = field
            disc = sample_disc(field, geo, lon, lat, radius_m=radius_m)
            disc_val = getattr(disc, f"{stat}_mm_h")
            mm_h = float(disc_val) if np.isfinite(disc_val) else 0.0
            # Yes/No raw probability — kept deterministic on purpose: the
            # isotonic curves were fitted on this binary forecast, so the
            # ensemble fraction goes into the separate ``p_ensemble`` field
            # instead of replacing ``p_rain`` (plan §A0, calibration honesty).
            p_raw = 1.0 if mm_h >= self._rain_threshold else 0.0
            cal = self._curves.get(int(lead))
            p_cal = float(cal.predict(p_raw)) if cal is not None else p_raw
            per_lead.append(PerLeadEntry(
                lead_min=int(lead),
                rain_rate_mm_h=mm_h,
                p_rain=p_raw,
                p_calibrated=p_cal,
                p_ensemble=(
                    ensemble.p_by_lead.get(int(lead)) if ensemble is not None else None
                ),
            ))
            if mm_h > peak_rate:
                peak_rate = mm_h
                peak_lead = int(lead)
            if eta_minutes is None and mm_h >= self._rain_threshold:
                eta_minutes = float(lead)

        # rain_incoming with persistence (two consecutive cycles).
        wet_predicted = eta_minutes is not None
        self._rain_incoming_streak = (
            self._rain_incoming_streak + 1 if wet_predicted else 0
        )
        rain_incoming = self._rain_incoming_streak >= 2

        # Confidence.
        volatility = intensity_volatility_from_disc(stats_prev.max_mm_h, stats_now.max_mm_h)
        divergence = motion_divergence(vy, vx)
        conf = compute_confidence(
            horizon_minutes=30.0,
            frame_age_seconds=frame_age_s,
            intensity_volatility=volatility,
            motion_divergence=divergence,
            n_frames=len(composites),
        )

        compute_ms = (time.perf_counter() - t_compute) * 1000

        # Frame rendering — kicked off here so the manifest references the
        # same per-cycle state we're about to emit. Render time is tracked
        # separately so users can see it on /state.json.
        #
        # Public mode (Phase C §P1) skips this block entirely: the home crop
        # and the OSM basemap it draws on exist only to serve /frames/*,
        # which the public instance hides — ~3.5 s of CPU per cycle plus one
        # network fetch, for nobody. Everything the public site consumes
        # (national artifacts, state writing) is below and untouched.
        # ``render_ms`` stays 0.0, exactly as it does when a render fails.
        render_ms = 0.0
        bearing_compass = _bearing_compass_label(disc_dy_per_min, disc_dx_per_min)
        if self.config.server.public_mode:
            _log.debug("render_skipped_public_mode")
        else:
            try:
                self._ensure_basemap()
                now_subline = _build_now_subline(
                    stats_now=stats_now,
                    eta_minutes=eta_minutes,
                    peak_rate=peak_rate,
                    peak_lead=peak_lead,
                )
                apng_bytes, render_ms = render_frames(
                    composites=composites,
                    rain_now=rain_now,
                    vy=vy, vx=vx,
                    dt_min=dt_min,
                    frame_age_min=frame_age_min,
                    geo=geo,
                    home_lat=lat, home_lon=lon,
                    radius_km=self.config.home.radius_km,
                    out_dir=self._frames_dir,
                    now_stats_subline=now_subline,
                    disc_motion_dy_per_min=disc_dy_per_min,
                    disc_motion_dx_per_min=disc_dx_per_min,
                    disc_motion_speed_kmh=disc_speed_kmh,
                    disc_motion_bearing_from=bearing_compass,
                    basemap=self._basemap,
                    forecast_fields=render_fields,
                    advection_backend=self.config.forecast.advection_backend,
                )
                # APNG to disk too — served at /frames/loop.png so the HA
                # image entity can fetch a single self-animating artifact.
                _atomic_write_bytes(self._frames_dir / "loop.png", apng_bytes)
            except Exception as exc:  # noqa: BLE001
                # A render failure shouldn't kill the cycle — state.json still
                # gets written, the Lovelace card just won't have a fresh loop.
                _log.warning("render_failed", error=str(exc))
        # The loop fields are the render's alone (the per-lead overlays keep
        # their own references); release them before the artifact writes.
        render_fields = None

        # National artifacts (plan §A2). The in-memory products are published
        # for the /forecast lookup (plan §A3) even when the disk write fails —
        # memory and disk are independent consumers of the same reduction.
        # Artifact failure follows the render policy: warn, never kill the cycle.
        national_ms = ensemble.national_ms if ensemble is not None else 0.0
        artifact_bytes = 0
        if ensemble is not None and ensemble.national is not None:
            t_art = time.perf_counter()
            # OBSERVED rain on the product grid, from the same ``rain_now``
            # the "now" overlay is rendered from and the same downsample
            # factor the ensemble reduced with — so it aligns pixel-for-
            # pixel with p_rain / eta / intensity / motion. This is the
            # only served grid that answers "is it raining at this point
            # RIGHT NOW": the ensemble's first timestep is already ~10 min
            # out, so a point under a shower that clears within 10 min
            # reads as a fresh arrival on the ETA grid alone. ~17 ms on
            # the full 1728×1984 composite. A failure costs the observed
            # grid, not the cycle.
            observed_grid: np.ndarray | None = None
            try:
                observed_grid = observed_rain_grid(
                    rain_now,
                    downsample_factor=ensemble.national.downsample_factor,
                    pixel_km=pixel_km,
                )
            except Exception as exc:  # noqa: BLE001
                _log.warning("observed_grid_failed", error=str(exc))
            # DETERMINISTIC forecast series on the same product grid, from
            # the same fields the overlays are drawn from and through the
            # same reduction — so the panel's headline, the loop frame it
            # sits next to and the ETA grid all read one pixel. Lead 0 is
            # the field advected to ``generated_at``: the answer to "is it
            # raining here now" that the 14-24 min old composite cannot
            # give. ~16 ms per lead; a failure costs the series, not the
            # cycle.
            #
            # ONE generation instant for the series, the snapshot and the
            # artifacts: a client must be able to add a lead to it and land
            # on the frame the manifest says is valid then.
            generated_at_utc = datetime.now(timezone.utc)
            forecast_grids: dict[int, np.ndarray] | None = None
            try:
                factor = ensemble.national.downsample_factor
                fields: dict[int, np.ndarray] = {0: forecast_now_field}
                for lead in self.config.forecast.leads_min:
                    if int(lead) != 0 and int(lead) in overlay_fields:
                        fields[int(lead)] = overlay_fields[int(lead)]
                forecast_grids = {
                    lead: observed_rain_grid(
                        fld, downsample_factor=factor, pixel_km=pixel_km,
                    )
                    for lead, fld in sorted(fields.items())
                }
            except Exception as exc:  # noqa: BLE001
                _log.warning("forecast_grids_failed", error=str(exc))
            self._national_latest = NationalSnapshot(
                ensemble.national,
                composite_now.timestamp_utc,
                observed_grid,
                forecast_grids,
                generated_at_utc,
                rain_mm_h=rain_now,
                pixel_km=pixel_km,
            )
            # H-P: the served points' feature rows and post-processed
            # probabilities, published right beside the snapshot they were
            # read off. Same instant, same grids, same frame stamp — the
            # push fan-out and the gauge scoreboard both check
            # ``radar_ts_utc`` before trusting either object.
            self._publish_postprocess(
                keys=pp_keys,
                grid_features=pp_grid,
                points=ensemble.points,
                products=ensemble.national,
                native=pp_native,
                radar_ts_utc=composite_now.timestamp_utc,
                generated_at_utc=generated_at_utc,
                frame_age_min=frame_age_min,
                rain_mm_h=rain_now,
                vy=vy,
                vx=vx,
                pixel_km=pixel_km,
                dt_min=dt_min,
                bulk_vy=motion_bulk_vy,
                bulk_vx=motion_bulk_vx,
                stalled_share=motion_stalled_share,
                rain_prev10_mm_h=rain_prev,
                rain_prev20_mm_h=rain_prev20,
            )
            # R2 cell-motion grids: the display product, on the product
            # grid, in km/h. Fed the COMPLETED flow — the same array the
            # overlays and STEPS ran on — so the arrow the user clicks and
            # the motion the loop shows are one number. It used to be the
            # raw estimate, on the argument that "on the echo the vector is
            # the measured optical flow"; since the H-F hotfix that is no
            # longer what the forecast advects with, and drawing the
            # measured-but-stalled vector next to a loop that moves would
            # be a straight contradiction (2026-09-08). Off the echo,
            # ``motion_grids_kmh`` still runs its own nearest-cells
            # completion rather than the national bulk (issue #6). A
            # failure here costs the click-anywhere arrow, not the cycle.
            motion_east = motion_north = None
            try:
                motion_east, motion_north = motion_grids_kmh(
                    vy, vx, rain_now,
                    pixel_km=float(composite_now.xscale_m) / 1000.0,
                    # ``vy``/``vx`` are pixels per inter-frame interval.
                    timestep_min=dt_min,
                    downsample_factor=ensemble.national.downsample_factor,
                    support_threshold_mm_h=self._rain_threshold,
                )
            except Exception as exc:  # noqa: BLE001
                _log.warning("motion_grids_failed", error=str(exc))
            try:
                art = write_national_artifacts(
                    ensemble.national,
                    geo=geo,
                    radar_ts_utc=composite_now.timestamp_utc,
                    generated_at_utc=generated_at_utc,
                    overlay_fields_mm_h=overlay_fields,
                    out_dir=self._national_dir,
                    keep_cycles=self.config.forecast.national.keep_cycles,
                    motion_east_kmh=motion_east,
                    motion_north_kmh=motion_north,
                    observed_mm_h=observed_grid,
                    forecast_mm_h=forecast_grids,
                    # The lead-0 forecast as an overlay frame too: the loop
                    # frame nearest wall-clock now, beside the lead-0
                    # observation it must not be confused with.
                    overlay_now_forecast_mm_h=(
                        forecast_now_field if collect_overlays else None
                    ),
                    # §B4: null when the served grids are raw; otherwise
                    # fitted_at + curve-file echo + calibrated_leads.
                    calibration=self._national_calibration_manifest(ensemble.national),
                    # The honest horizon from now is this minus the
                    # manifest's ``frame_age_min`` — the site needs both
                    # numbers to know which leads the grids can answer.
                    ensemble_horizon_min=float(
                        self.config.forecast.steps.horizon_min
                    ),
                )
                artifact_bytes = art.bytes_written
            except Exception as exc:  # noqa: BLE001
                _log.warning("national_artifacts_failed", error=str(exc))
            national_ms += (time.perf_counter() - t_art) * 1000

        # H-P: the home point's post-processed probability, written BESIDE
        # ``p_calibrated`` rather than over it. Home is always the first
        # point the cycle scores, so this is a lookup, never a second
        # computation — and the frame guard is the same one every other
        # consumer applies before trusting the object.
        probability_source = "curve"
        post_latest = self._postprocess_latest
        if (
            post_latest is not None
            and post_latest.active
            and post_latest.radar_ts_utc == composite_now.timestamp_utc
        ):
            scored: list[PerLeadEntry] = []
            for entry in per_lead:
                value = post_latest.probability(lat, lon, entry.lead_min)
                if value is not None:
                    probability_source = "postprocess"
                scored.append(entry.model_copy(update={"p_post": value}))
            per_lead = scored

        # State payload.
        now_utc = datetime.now(timezone.utc)

        state = State(
            schema_version=1,
            generated_at=now_utc,
            radar=RadarBlock(
                latest_ts=composite_now.timestamp_utc,
                data_age_minutes=round(frame_age_min, 2),
            ),
            home=HomeBlock(
                lat=lat, lon=lon, radius_km=self.config.home.radius_km,
            ),
            now=NowBlock(
                rain_rate_mm_h=float(stats_now.max_mm_h)
                    if np.isfinite(stats_now.max_mm_h) else 0.0,
                rain_rate_p90_mm_h=float(stats_now.p90_mm_h)
                    if np.isfinite(stats_now.p90_mm_h) else 0.0,
                raining=bool(rn_result.state),
                raining_hysteresis_state="wet" if rn_result.state else "dry",
            ),
            forecast=ForecastBlock(
                method=method_used,  # type: ignore[arg-type]
                rain_incoming=rain_incoming,
                eta_minutes=eta_minutes,
                eta_p50_window_min=(
                    ensemble.eta_window_min if ensemble is not None else None
                ),
                peak_intensity_mm_h=peak_rate,
                peak_lead_min=peak_lead,
                per_lead=per_lead,
                probability_source=probability_source,  # type: ignore[arg-type]
            ),
            probabilistic=(
                ProbabilisticBlock(
                    n_members=ensemble.n_members,
                    # §B4: true only when EVERY served home lead went
                    # through a national curve; partial coverage stays
                    # false, with calibrated_leads naming the subset.
                    calibrated=(
                        ensemble.calibrated_leads is not None
                        and set(ensemble.calibrated_leads)
                        >= {int(lead) for lead in self.config.forecast.leads_min}
                    ),
                    eta_p50_window_min=ensemble.eta_window_min,
                    calibration_fitted_at=(
                        self._national_fitted_at
                        if ensemble.calibrated_leads else None
                    ),
                    calibrated_leads=(
                        list(ensemble.calibrated_leads)
                        if ensemble.calibrated_leads is not None else None
                    ),
                )
                if ensemble is not None
                else None
            ),
            motion=MotionBlock(
                dy_px_per_min=disc_dy_per_min,
                dx_px_per_min=disc_dx_per_min,
                speed_km_per_h=disc_speed_kmh,
                bearing_deg_from=bearing_from,
                stalled_share=round(motion_stalled_share, 3),
                flow_variant=motion_flow_variant,
            ),
            confidence=float(conf.score),
            calibration=CalibrationBlock(
                fitted_at=_parse_iso((self._calibration_metadata or {}).get("fitted_at")),
                n_events=(self._calibration_metadata or {}).get("n_samples"),
                brier_before=(self._calibration_metadata or {}).get("brier_before"),
                brier_after=(self._calibration_metadata or {}).get("brier_after"),
            ),
            diagnostics=DiagnosticsBlock(
                cycle_ms=0.0,  # filled in by caller (it knows the wall-clock total)
                fetch_ms=fetch_ms,
                compute_ms=compute_ms,
                render_ms=render_ms,
                ensemble_ms=ensemble.ensemble_ms if ensemble is not None else 0.0,
                national_ms=national_ms,
                artifact_bytes=artifact_bytes,
            ),
        )
        # Cross-cycle memory for the no-new-frame fast path: remember which
        # radar frame this state was computed from, and the state itself.
        # Set only on a fully successful compute, so a failed cycle can
        # never park a half-built state behind the fast path.
        self._last_frame_ts = composite_now.timestamp_utc
        self._last_state = state
        return state

    def _emit_unchanged_state(self, prev: State, fetch_ms: float) -> State:
        """The no-new-frame fast path's output (Phase B addendum).

        The previous good state verbatim, with only the clock-derived
        fields refreshed: ``generated_at`` (now) and
        ``radar.data_age_minutes`` (the unchanged frame has aged). Every
        cross-cycle state machine is left untouched — the rain_incoming
        streak, the raining_now hysteresis, ``_national_latest``, the
        rendered frames and national artifacts on disk all still describe
        the same radar observation, so the cycle behaves exactly as if it
        hadn't fired. ``diagnostics.compute_ms == 0.0`` (with
        ensemble/render/national all zeroed) is the distinguishable
        skipped-cycle marker, alongside the ``cycle_skipped_no_new_frame``
        log event.
        """
        now_utc = datetime.now(timezone.utc)
        frame_age_min = max(
            0.0,
            (now_utc - prev.radar.latest_ts).total_seconds() / 60.0,
        )
        _log.info(
            "cycle_skipped_no_new_frame",
            radar_ts=prev.radar.latest_ts.isoformat(),
            data_age_minutes=round(frame_age_min, 2),
            fetch_ms=round(fetch_ms, 1),
        )
        return prev.model_copy(
            update={
                "generated_at": now_utc,
                "radar": prev.radar.model_copy(
                    update={"data_age_minutes": round(frame_age_min, 2)},
                ),
                "diagnostics": DiagnosticsBlock(
                    cycle_ms=0.0,  # filled in by caller, as on the full path
                    fetch_ms=fetch_ms,
                    compute_ms=0.0,  # the skipped-cycle marker
                    render_ms=0.0,
                ),
            },
        )

    def _run_steps_ensemble(
        self,
        composites: list[RadarComposite],
        vy: np.ndarray,
        vx: np.ndarray,
        geo: CompositeGeo,
        *,
        frame_age_min: float,
        dt_min: float,
        points: Sequence[Any] | None = None,
    ) -> EnsembleOutcome | None:
        """Run STEPS and reduce it at home; None means "fall back" (plan §A0).

        Called from ``_compute_sync``, i.e. already inside the cycle's
        worker thread — the async-discipline contract holds. Every
        failure mode (disabled, < 3 frames, ``EnsembleUnavailable``, any
        exception from the vendored pysteps) logs a warning and returns
        None so the cycle emits exactly the deterministic-only state, with
        the additive ensemble fields left at their None/0 defaults.

        Lead-time bookkeeping: the ensemble timesteps count from
        radar-frame time while ``state.json`` leads are minutes from now,
        so timestep selection uses ``frame_age_corrected_leads`` and the
        results are reported under the nominal lead labels — mirroring the
        deterministic loop's ``lead + frame_age_min``.
        """
        steps_cfg = self.config.forecast.steps
        if not steps_cfg.enabled:
            return None
        if len(composites) < 3:
            _log.info(
                "ensemble_skipped",
                reason="insufficient_frames",
                n_frames=len(composites),
            )
            return None
        composite_now = composites[-1]

        # The STEPS timestep follows the measured frame spacing (Phase B
        # addendum: fullRange-only frames arrive every ~10 min, and STEPS'
        # AR(2) model assumes the forecast timestep equals the input frame
        # spacing). The horizon is fixed by config and measured from
        # radar-frame time, so the step count adapts:
        # ceil(horizon_min / timestep) — 9 steps at the 10-min cadence for
        # the default 90 min horizon. That 90 is 60 min of served lead plus
        # the frame age at compute; at a 60 min horizon the honest horizon
        # from now was only ~43 min and the last timesteps collapsed
        # P(<=45)/P(<=60) onto one another.
        # ``dt_min`` arrives sanitised (> 0) from ``_compute_sync``.
        timestep_min = float(dt_min)
        horizon_min = float(steps_cfg.horizon_min)
        # The step COUNT comes from the nominal cadence, not the measured
        # spacing: DMI stamps some frames at :01 s, so the measured dt is
        # 9.983 / 10.0 / 10.017 min and ceil(90 / dt) flipped between 10
        # and 9 steps from cycle to cycle (2026-09-27 review). The
        # timestep itself stays the measured dt — the flow is in pixels
        # per measured interval — so only the flipping cycles change, and
        # only by dropping a timestep past the configured horizon.
        n_timesteps = max(
            1, math.ceil(horizon_min / _nominal_timestep_min(timestep_min) - 1e-9),
        )

        # ``run_ensemble`` wants velocity in pixels per STEPS timestep; the
        # Farnebäck flow is pixels per inter-frame interval (``dt_min``).
        # With the timestep derived from ``dt_min`` this rescale is the
        # identity; it is kept generalised so the unit contract survives
        # any future decoupling of timestep from frame spacing.
        if abs(dt_min - timestep_min) > 1e-6:
            scale = np.float32(timestep_min / dt_min)
            vy = vy * scale
            vx = vx * scale

        t_ens = time.perf_counter()
        try:
            forecast = run_ensemble(
                [c.reflectivity_dbz for c in composites[-3:]],
                vy, vx,
                zr_a=composite_now.zr_a,
                zr_b=composite_now.zr_b,
                n_timesteps=n_timesteps,
                timestep_min=timestep_min,
                n_ens_members=steps_cfg.ensemble_size,
                n_cascade_levels=steps_cfg.n_cascade_levels,
                threshold_mm_h=self._rain_threshold,
                downsample_factor=steps_cfg.downsample_factor,
                pixel_scale_m=float(composite_now.xscale_m),
                # Seed stays run_ensemble's fixed default (42) for now.
                # Review R4b measured a per-cycle seed
                # (``ensemble_seed(composite_now.timestamp_utc)``) on a
                # 30-day replay: raw-curve BSS +0.011..+0.016 and push
                # precision +0.007..+0.011, but served p_post BSS
                # -0.0004..-0.0016 (CI excludes 0) — the post-processor
                # was fitted on fixed-seed rows. Switch together with a
                # refit on per-cycle-seed replays.
            )
        except Exception as exc:  # noqa: BLE001 — includes EnsembleUnavailable
            _log.warning(
                "ensemble_failed",
                error=str(exc),
                elapsed_ms=round((time.perf_counter() - t_ens) * 1000, 1),
            )
            return None
        ensemble_ms = (time.perf_counter() - t_ens) * 1000

        nominal_leads = [int(lead) for lead in self.config.forecast.leads_min]
        corrected_leads = frame_age_corrected_leads(
            nominal_leads,
            frame_age_min,
            n_timesteps=n_timesteps,
            timestep_min=timestep_min,
        )
        national: NationalProducts | None = None
        national_ms = 0.0
        point_products: PointProducts | None = None
        try:
            home = aggregate_at_home(
                forecast,
                geo,
                self.config.home.lon,
                self.config.home.lat,
                radius_m=self.config.home.radius_km * 1000.0,
                threshold_mm_h=self._rain_threshold,
                timestep_min=timestep_min,
                leads_min=corrected_leads,
                downsample_factor=steps_cfg.downsample_factor,
            )
            # National ×4 product grids (plan §A1) — same ensemble, same
            # threshold, same frame-age convention as the home reduction, so
            # the §A4 agreement at the home pixel holds by construction. A
            # failure here degrades the website products only; the home
            # forecast above is already safe.
            nat_cfg = self.config.forecast.national
            if nat_cfg.enabled:
                t_nat = time.perf_counter()
                try:
                    # §B4: the calibrated grid REPLACES the raw one — one
                    # grid set served (raw is recoverable by inverting the
                    # published breakpoints). ``national`` is still
                    # assigned by exactly one expression, so a calibration
                    # failure leaves it None (a products failure) rather
                    # than half-calibrated grids the manifest's metadata
                    # would then misdescribe. One np.interp per lead grid —
                    # O(grid), inside the existing national timing.
                    raw_national = national_products(
                        forecast,
                        leads_min=nat_cfg.leads_min,
                        threshold_mm_h=self._rain_threshold,
                        timestep_min=timestep_min,
                        frame_age_min=frame_age_min,
                        downsample_factor=steps_cfg.downsample_factor,
                    )
                    # H-P: the UNcalibrated fractions at the served points,
                    # read before the line below replaces the grids. The
                    # model's main predictor is the raw fraction and its
                    # baseline is the calibrated one, so both have to
                    # survive the swap — the same reason the replay keeps
                    # ``raw_p_rain`` across it.
                    point_products = _read_points(
                        raw_national, points,
                        # The whole raw grid set survives the swap only
                        # where something can read it: the on-demand
                        # ``/forecast`` scoring path, which needs a model.
                        keep_grids=self._postprocess.active,
                        # v2/F4: the members themselves, at the same
                        # pixels, before the ``finally`` below drops them.
                        ensemble=forecast,
                        threshold_mm_h=self._rain_threshold,
                    )
                    national = self._calibrate_national(raw_national)
                    del raw_national
                except Exception as exc:  # noqa: BLE001
                    _log.warning("national_products_failed", error=str(exc))
                national_ms = (time.perf_counter() - t_nat) * 1000
        except Exception as exc:  # noqa: BLE001
            _log.warning("ensemble_aggregate_failed", error=str(exc))
            return None
        finally:
            # Memory hygiene: the array is
            # ``n_ens_members × n_timesteps × 432 × 496`` float32, and
            # n_timesteps now follows ``horizon_min`` — ~154 MB at 24
            # members × 9 steps (~103 MB at the old 6). Drop it as soon as
            # the home + national reductions are done: the retained
            # products are ~7 MB of derived grids, never the raw ensemble.
            del forecast

        # ETA quantiles are minutes from radar-frame time → shift to minutes
        # from now (same frame-age convention as the leads above).
        if math.isfinite(home.eta_p25_min) and math.isfinite(home.eta_p75_min):
            eta_window = (
                max(0.0, home.eta_p25_min - frame_age_min),
                max(0.0, home.eta_p75_min - frame_age_min),
            )
        else:
            eta_window = None

        # Report under the nominal labels (order preserved by aggregate_at_home).
        p_by_lead = {
            lead: float(p)
            for lead, p in zip(nominal_leads, home.probability_by_lead)
        }
        # §B4: the pooled national curves also calibrate the home
        # ``p_ensemble`` (one curve set, one truth — the home point's rows
        # are in the pool). Leads without a curve stay raw — never
        # interpolated between neighbouring leads' curves — and the exact
        # calibrated subset is reported so the flags can't lie. Same
        # float32 arithmetic as the grid path, so the §A4 home-pixel
        # agreement survives calibration by construction.
        calibrated_leads: tuple[int, ...] | None = None
        if self._national_curves:
            done: list[int] = []
            for lead in nominal_leads:
                curve = self._national_curves.get(lead)
                if curve is not None:
                    p_by_lead[lead] = float(curve.predict(p_by_lead[lead]))
                    done.append(lead)
            # Same guard as the grids: "rain within L" must never be less
            # likely than "rain within a shorter L" (see _calibrate_national).
            p_by_lead.update(
                enforce_lead_monotonic({lead: p_by_lead[lead] for lead in done})
            )
            calibrated_leads = tuple(done)
        _log.info(
            "ensemble_ok",
            n_members=home.n_members,
            ensemble_ms=round(ensemble_ms, 1),
            eta_window_min=eta_window,
        )
        return EnsembleOutcome(
            p_by_lead=p_by_lead,
            eta_window_min=eta_window,
            n_members=home.n_members,
            ensemble_ms=ensemble_ms,
            national=national,
            national_ms=national_ms,
            calibrated_leads=calibrated_leads,
            points=point_products if national is not None else None,
        )

    # -- post-processing (Phase H, H-P) -------------------------------------

    def _serving_points(self) -> list[tuple[float, float]]:
        """Every point this cycle should score, deduplicated, home first.

        Runs inside the cycle worker, so a source may block on SQLite or
        on a points file. A source that raises is skipped with one log
        line: a broken subscription store must cost the post-processed
        probability, never the nowcast.

        Two points that round to the same coordinate are one point — the
        rounding is far finer than the 500 m pixel, so this only ever
        merges rows that would have read the same pixel anyway, and it is
        what keeps a gauge station and a subscriber at the same address
        from being computed twice.
        """
        home = point_key(self.config.home.lat, self.config.home.lon)
        keys: list[tuple[float, float]] = [home]
        seen = {home}
        for name, provider in self._point_sources:
            try:
                points = list(provider())
            except Exception as exc:  # noqa: BLE001 — one bad source only
                _log.warning(
                    "postprocess_points_failed", source=name, error=str(exc),
                )
                continue
            for lat, lon in points:
                try:
                    key = point_key(lat, lon)
                except (TypeError, ValueError):
                    continue
                if key in seen:
                    continue
                seen.add(key)
                keys.append(key)
                if len(keys) >= _MAX_POSTPROCESS_POINTS:
                    _log.warning(
                        "postprocess_points_truncated",
                        limit=_MAX_POSTPROCESS_POINTS,
                    )
                    return keys
        return keys

    def _station_radar_km(self, lat: float, lon: float) -> float:
        """Great-circle km to the nearest DMI radar, memoised per point."""
        key = point_key(lat, lon)
        hit = self._radar_km.get(key)
        if hit is None:
            hit = float(nearest_radar_km(float(lat), float(lon)))
            self._radar_km[key] = hit
        return hit

    def _publish_postprocess(
        self,
        *,
        keys: Sequence[tuple[float, float]],
        grid_features: dict[str, np.ndarray] | None,
        points: PointProducts | None,
        products: NationalProducts,
        native: Sequence[Any],
        radar_ts_utc: datetime,
        generated_at_utc: datetime,
        frame_age_min: float,
        rain_mm_h: np.ndarray,
        vy: np.ndarray,
        vx: np.ndarray,
        pixel_km: float,
        dt_min: float,
        bulk_vy: float,
        bulk_vx: float,
        stalled_share: float,
        rain_prev10_mm_h: np.ndarray | None = None,
        rain_prev20_mm_h: np.ndarray | None = None,
    ) -> None:
        """Assemble and score this cycle's feature rows; publish the result.

        Best-effort by construction: every failure mode leaves
        ``postprocess_latest`` at the previous cycle's object, whose
        ``radar_ts_utc`` no longer matches the frame — which is exactly
        how every consumer already decides not to use it.

        The three decision columns the design also reads
        (``observed_mm_h``, ``eta_min``, ``intensity_mm_h``) are sampled
        here and handed to the model, but are NOT written into the feature
        row: the decision schema already carries them, and one column has
        one writer.

        The two gauge blocks come out of ONE store read (v2/S1): ``g_*``
        from the per-point series, ``ng_*`` from the whole-catalogue slot
        table the same read digested. Both are best-effort and say so in
        their own indicator column — ``g_known`` = 0 for a point with no
        gauge, ``ng_frame_ok`` = 0 for a cycle with no usable motion frame
        — and a read that failed leaves the neighbour block null rather
        than zero, because a zero there would be a claim about the gauge
        network.

        The grids and flow are published alongside as a
        :class:`~dmi_nowcast_sidecar.push.postprocess.PostprocessContext`,
        and ONLY while a model is loaded: they are ~80 MB held for the
        life of the cycle (since review R4a, which added the two previous
        rain fields and the ensemble-shape grids so a clicked pixel no
        longer serves those columns NaN), and without a model nothing
        could read them. A context missing one of those families is logged
        once (``postprocess_point_incomplete``).
        A cycle that publishes nothing leaves the previous context in
        place, stamped with the previous frame — which is exactly how
        every reader already decides not to use it.
        """
        if not keys or grid_features is None or points is None:
            return
        try:
            # v2: the two feature blocks that do not come off the anchor
            # grid. Merged into a COPY — the caller's dict belongs to the
            # cycle, and a later reader of it must not find columns that
            # were assembled here.
            grid_features = {**grid_features, **points.ens_features}
            # The gauge block is written even with no archive behind it —
            # a deployment without a corpus, or a read that failed. Every
            # ``g_*`` value is then null and ``g_known`` is 0, which is the
            # honest reading: the indicator that says "no gauge
            # measurement backs this row" must never itself be missing, or
            # the design imputes a training mean for it.
            gauge = self._gauge_history
            gauge_lag_min = (
                core_postprocess.DEFAULT_GAUGE_LAG_MIN
                if gauge is None else float(gauge.lag_min)
            )
            slots: list[Any] = [None] * len(keys)
            # ONE read for both gauge blocks: the per-point series below
            # and the whole-catalogue slot table the neighbour block needs.
            # None here means "no archive, or a read that failed", and both
            # blocks then say so in the way their own indicator column can.
            read: GaugeCycleRead | None = None
            if gauge is not None:
                try:
                    read = gauge.read(generated_at_utc)
                    slots = read.series_for(keys)
                except Exception as exc:  # noqa: BLE001 — the gauge archive
                    # is a second store on a second volume; a bad read
                    # costs the g_* columns, never the cycle's features.
                    read = None
                    _log.warning(
                        "postprocess_gauge_features_failed", error=str(exc),
                    )
            grid_features.update(
                core_postprocess.station_gauge_features(
                    slots,
                    now_utc=generated_at_utc,
                    lag_min=gauge_lag_min,
                ),
            )
            # v2/S1: what the gauges AROUND each point measured, in the
            # cycle's own motion frame. Unlike ``g_*`` this block has a real
            # answer at a point with no gauge on it, which is every
            # subscriber's address — and unlike ``g_*`` it needs the whole
            # catalogue, which is why the read above is not restricted to
            # the cycle's own points. Computed only from a read that
            # happened: a null block is the honest reading of "no archive",
            # where a zero would read as "no rain upstream".
            bulk_kmh, bulk_dir_deg = row_bulk_motion(grid_features)
            if read is not None:
                try:
                    grid_features.update(neighbour_features(
                        read, keys,
                        now_utc=generated_at_utc,
                        bulk_kmh=bulk_kmh,
                        bulk_dir_deg=bulk_dir_deg,
                        lag_min=gauge_lag_min,
                    ))
                except Exception as exc:  # noqa: BLE001 — as above: the
                    # block, never the cycle. The columns stay NaN.
                    _log.warning(
                        "postprocess_neighbour_features_failed",
                        error=f"{type(exc).__name__}: {exc}",
                    )
            shared: list[dict[str, Any]] = []
            observed = observed_at(rain_mm_h, pixel_km, native)
            for index, pixel in enumerate(points.pixels):
                if pixel is None:
                    shared.append(
                        {"observed_mm_h": None, "eta_min": None,
                         "intensity_mm_h": None},
                    )
                    continue
                row, col = pixel
                shared.append({
                    "observed_mm_h": observed[index],
                    "eta_min": finite_or_none(products.eta_min[row, col]),
                    "intensity_mm_h": finite_or_none(
                        products.intensity_mm_h[row, col],
                    ),
                })
            self._postprocess_latest = build_cycle_postprocess(
                self._postprocess,
                radar_ts_utc=radar_ts_utc,
                generated_at_utc=generated_at_utc,
                keys=keys,
                grid_features=grid_features,
                raw_fractions=points.raw_fractions,
                shared=shared,
                station_radar_km=[
                    self._station_radar_km(lat, lon) for lat, lon in keys
                ],
                leads=products.leads_min,
                season=core_postprocess.season_of_month(generated_at_utc.month),
                hour_utc=generated_at_utc.hour,
                frame_age_min=frame_age_min,
                onset_table=self._onset_postprocess,
            )
            self._postprocess_context = (
                PostprocessContext(
                    radar_ts_utc=radar_ts_utc,
                    generated_at_utc=generated_at_utc,
                    rain_mm_h=rain_mm_h,
                    vy=vy,
                    vx=vx,
                    raw_fraction_grids=dict(points.raw_grids or {}),
                    leads=tuple(int(lead) for lead in products.leads_min),
                    pixel_km=float(pixel_km),
                    dt_min=float(dt_min),
                    bulk_vy=float(bulk_vy),
                    bulk_vx=float(bulk_vx),
                    stalled_share=float(stalled_share),
                    season=core_postprocess.season_of_month(
                        generated_at_utc.month,
                    ),
                    hour_utc=generated_at_utc.hour,
                    frame_age_min=float(frame_age_min),
                    # The gauge read, by reference, so a clicked pixel gets
                    # the same ``ng_*`` block a served point got — off the
                    # same slot table, the same catalogue and the same bulk
                    # motion. Nothing here is a grid, so it adds kilobytes
                    # to a context that already holds ~45 MB.
                    gauge_table=None if read is None else read.table,
                    gauge_coords={} if read is None else read.coords,
                    gauge_stations={} if read is None else read.stations,
                    bulk_kmh=bulk_kmh,
                    bulk_dir_deg=bulk_dir_deg,
                    gauge_lag_min=gauge_lag_min,
                    # Review R4a: the history and ensemble blocks, so a
                    # clicked pixel no longer serves them NaN (which the
                    # trees read as 0). By reference; the cycle is done
                    # with them.
                    rain_prev10_mm_h=rain_prev10_mm_h,
                    rain_prev20_mm_h=rain_prev20_mm_h,
                    ens_grids=dict(points.ens_grids or {}),
                )
                if self._postprocess.active and points.raw_grids
                else None
            )
            # Requests the on-demand path answered with a family missing
            # during the PREVIOUS context's life; reset for this one.
            incomplete_served = self._pp_incomplete_served
            self._pp_incomplete_served = 0
            context = self._postprocess_context
            missing = () if context is None else context.missing_families()
            if missing:
                _log.warning(
                    "postprocess_point_incomplete",
                    families=list(missing),
                    radar_ts=radar_ts_utc.isoformat(),
                    note=(
                        "on-demand /forecast rows serve these columns NaN "
                        "this cycle; the trees read NaN there as 0"
                    ),
                )
            latest = self._postprocess_latest
            _log.info(
                "postprocess_cycle",
                points=len(keys),
                active=latest.active,
                leads=list(latest.leads),
                fitted_at=latest.fitted_at_utc,
                onset_leads=sorted(latest.p_onset),
                on_demand=context is not None,
                # Review R4a: NaN cells this cycle's table handed the models
                # in design columns they never saw a NaN in (the trees read
                # them as 0). Non-zero is a silent input fault — typically
                # a failed ensemble-feature read — never a legitimate null.
                nan_blind_cells=sum(latest.blind_nan.values()),
                nan_blind_columns=dict(sorted(latest.blind_nan.items())),
                onset_nan_blind_cells=sum(latest.onset_blind_nan.values()),
                on_demand_incomplete_missing=list(missing),
                on_demand_incomplete_served_prev=incomplete_served,
                # How many points the neighbour block actually answered
                # for, per cycle. A family that quietly stopped being
                # computed is indistinguishable from one that is honestly
                # null unless somebody counts.
                **neighbour_counts(grid_features),
            )
        except Exception as exc:  # noqa: BLE001 — see the docstring
            _log.warning("postprocess_cycle_failed", error=str(exc))

    def _calibrate_national(self, products: NationalProducts | None) -> NationalProducts | None:
        """Map each lead's ``p_rain`` grid through that lead's national curve (§B4).

        Vectorised piecewise-linear interpolation over the breakpoints
        (``IsotonicCalibrator.predict`` → one ``np.interp`` per grid; NaN
        passes through). Leads with no curve keep their RAW grid — never
        interpolated between leads' curves. No-op (same object back) when no
        national curves are loaded or ``products`` is None.

        The calibrated grids then go through
        :func:`~dmi_nowcast_core.national.enforce_lead_monotonic`, because
        the curves are fitted per lead with nothing tying them together and
        the served claim "rain within L" must never be less likely than the
        window it contains. Uncalibrated leads are deliberately left out of
        that pass: their raw grids are not on the calibrated scale, so
        lifting one against the other would compare two different things.
        """
        if products is None or not self._national_curves:
            return products
        p_rain: dict[int, np.ndarray] = {}
        calibrated: dict[int, np.ndarray] = {}
        for lead in products.leads_min:
            grid = products.p_rain[int(lead)]
            curve = self._national_curves.get(int(lead))
            if curve is None:
                p_rain[int(lead)] = grid
            else:
                p_rain[int(lead)] = calibrated[int(lead)] = curve.predict(grid)
        # ``p_rain[L]`` is P(rain WITHIN L), so longer leads contain shorter
        # ones; per-lead curves are fitted independently and can invert that.
        p_rain.update(enforce_lead_monotonic(calibrated))
        return replace(products, p_rain=p_rain)

    def _national_calibration_manifest(self, products: NationalProducts) -> dict | None:
        """The manifest's ``calibration`` block for one cycle's grids (§B4).

        None when the served grids are raw (no curves loaded, or none
        covering a served lead) — the manifest then carries
        ``"calibration": null``. Otherwise: the curve file's ``fitted_at``,
        its metadata echo (n_samples / brier if present), and the exact
        leads whose grids were calibrated.
        """
        if not self._national_curves:
            return None
        cal_leads = [
            int(lead) for lead in products.leads_min
            if int(lead) in self._national_curves
        ]
        if not cal_leads:
            return None
        meta = self._national_calibration_metadata or {}
        block: dict[str, Any] = {
            "fitted_at": meta.get("fitted_at"),
            "calibrated_leads": cal_leads,
        }
        for key in ("n_samples", "n_events", "n_points", "brier_before", "brier_after"):
            if key in meta:
                block[key] = meta[key]
        return block

    def _ensure_basemap(self) -> None:
        """Lazy-load the OSM basemap on first cycle; cached on disk after."""
        if self._basemap is not None or self._basemap_attempted:
            return
        self._basemap_attempted = True
        try:
            self._basemap = build_basemap(
                home_lat=self.config.home.lat,
                home_lon=self.config.home.lon,
                zoom_km=100.0,
                output_px=(500, 500),
                cache_dir=self._basemap_dir,
            )
            _log.info("basemap_loaded", cached=(self._basemap is not None))
        except Exception as exc:  # noqa: BLE001
            _log.warning("basemap_load_failed", error=str(exc))


def _build_now_subline(
    *,
    stats_now,
    eta_minutes: float | None,
    peak_rate: float,
    peak_lead: int,
) -> str:
    """Human-readable subline on the 'now' frame.

    Mirrors the integration's overlay caption: current intensity, ETA, peak
    forecast. Kept short so it fits the overlay band.
    """
    parts: list[str] = []
    if np.isfinite(stats_now.max_mm_h) and stats_now.max_mm_h > 0.0:
        parts.append(f"now {stats_now.max_mm_h:.1f} mm/h")
    else:
        parts.append("now dry")
    if eta_minutes is not None:
        parts.append(f"ETA +{int(eta_minutes)} min")
    if peak_rate > 0.0:
        parts.append(f"peak {peak_rate:.1f} mm/h at +{peak_lead}")
    return "  ·  ".join(parts)


def _disc_motion(
    rain_now: np.ndarray,
    vy: np.ndarray,
    vx: np.ndarray,
    geo: CompositeGeo,
    composite: RadarComposite,
    lon: float,
    lat: float,
    dt_min: float,
) -> tuple[float, float]:
    """Rain-weighted mean motion within 120 km of home, normalised to /min."""
    home = geo.lonlat_to_grid(lon, lat)
    hr, hc = int(round(home.row)), int(round(home.col))
    search_px = int(round(120_000 / composite.xscale_m))
    rs = slice(max(0, hr - search_px), min(rain_now.shape[0], hr + search_px + 1))
    cs = slice(max(0, hc - search_px), min(rain_now.shape[1], hc + search_px + 1))
    lr, lvy, lvx = rain_now[rs, cs], vy[rs, cs], vx[rs, cs]
    weights = np.where(
        np.isfinite(lr) & (lr > 0.1) & np.isfinite(lvy) & np.isfinite(lvx),
        lr, 0.0,
    )
    w_sum = float(weights.sum())
    if w_sum > 0:
        dvy = float((lvy * weights).sum() / w_sum) / max(dt_min, 1.0)
        dvx = float((lvx * weights).sum() / w_sum) / max(dt_min, 1.0)
    else:
        dvy = dvx = 0.0
    return dvy, dvx


def _read_points(
    products: NationalProducts,
    points: Sequence[Any] | None,
    *,
    keep_grids: bool = False,
    ensemble: np.ndarray | None = None,
    threshold_mm_h: float | None = None,
) -> PointProducts | None:
    """Per-point reads of the RAW national grids (H-P).

    ``points`` are the fractional NATIVE indices the cycle already
    projected for the feature extraction; the product pixel comes off them
    through ``national_sample.product_pixel_of``, which is the same
    arithmetic ``/forecast``, the push fan-out and the browser sampler use.
    A point off the product grid contributes ``None`` at every lead —
    unknown, never 0 %.

    ``keep_grids`` additionally keeps the raw grids themselves alive past
    ``_calibrate_national``, for the on-demand ``/forecast`` lookup. ~7 MB
    of float32 at the shipped downsample, so the cycle only asks for it
    when a post-processing model is actually loaded.

    ``ensemble`` is the array the products were just reduced from, and is
    read here for the v2 ensemble-shape features — at the same pixels, in
    the same call, in the one window before the cycle drops ~150 MB of
    members. A failure there costs those columns and not the fractions:
    the served probability must never depend on a feature.
    """
    if not points:
        return None
    pixels = tuple(
        product_pixel_of(products, idx.row, idx.col) for idx in points
    )
    raw: dict[int, tuple[float | None, ...]] = {}
    for lead in products.leads_min:
        grid = products.p_rain[int(lead)]
        raw[int(lead)] = tuple(
            None if pixel is None else finite_or_none(grid[pixel[0], pixel[1]])
            for pixel in pixels
        )
    ens: dict[str, np.ndarray] = {}
    if ensemble is not None:
        try:
            ens = core_postprocess.ensemble_point_features(
                ensemble, pixels,
                leads_min=products.leads_min,
                threshold_mm_h=(
                    products.threshold_mm_h if threshold_mm_h is None
                    else float(threshold_mm_h)
                ),
                timestep_min=products.timestep_min,
                frame_age_min=products.frame_age_min,
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning("postprocess_ensemble_features_failed", error=str(exc))
    # Review R4a: the same columns at every pixel, for a point the cycle
    # never heard of — only where something can read them (``keep_grids``,
    # i.e. a model is loaded). Same arguments as the point call above, so
    # each pixel is bit-identical to what a served point there got.
    ens_grids: dict[str, np.ndarray] | None = None
    if ensemble is not None and keep_grids:
        try:
            ens_grids = core_postprocess.ensemble_grid_features(
                ensemble,
                leads_min=products.leads_min,
                threshold_mm_h=(
                    products.threshold_mm_h if threshold_mm_h is None
                    else float(threshold_mm_h)
                ),
                timestep_min=products.timestep_min,
                frame_age_min=products.frame_age_min,
            )
        except Exception as exc:  # noqa: BLE001 — costs the on-demand
            # block only; ``PostprocessContext.missing_families`` says so.
            _log.warning("postprocess_ensemble_grids_failed", error=str(exc))
    return PointProducts(
        pixels=pixels,
        raw_fractions=raw,
        raw_grids=(
            {int(lead): products.p_rain[int(lead)] for lead in products.leads_min}
            if keep_grids else None
        ),
        ens_features=ens,
        ens_grids=ens_grids,
    )


def _bearing_from_deg(dy_per_min: float, dx_per_min: float) -> float:
    """Compass bearing the rain is coming FROM (0° = from north, 90° = from
    east), the same convention as :func:`_bearing_compass_label`.

    Motion ``(dy, dx)`` is image-space: +dy moves south, +dx moves east.
    The heading the rain moves TOWARD is ``atan2(dx, -dy)`` (east = 90°);
    the "from" bearing is the opposite, ``atan2(-dx, dy)``. So east-moving
    rain comes from 270° (W) and south-moving rain from 0° (N).

    Until 2026-09-27 this added a further 180°, reporting the heading
    instead: east-moving rain read 90° while the compass label beside it
    (and the loop's arrow caption) said W.
    """
    if dy_per_min == 0 and dx_per_min == 0:
        return 0.0
    return math.degrees(math.atan2(-dx_per_min, dy_per_min)) % 360.0


def _nominal_timestep_min(dt_min: float) -> float:
    """The nominal frame cadence behind a measured inter-frame spacing:
    ``dt_min`` rounded to the nearest half minute (9.983 and 10.017 → 10.0).

    DMI's frame timestamps jitter by a second (``:00`` vs ``:01``), which
    is noise, not cadence. Anything below a quarter minute (a degenerate
    spacing) is returned unchanged rather than rounded to zero.
    """
    nominal = round(float(dt_min) * 2.0) / 2.0
    return nominal if nominal > 0 else float(dt_min)


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write ``data`` to ``target`` atomically (tempfile in same dir → replace)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(target)


def _file_stamp(path: Path) -> tuple[int, int] | None:
    """``(mtime_ns, size)`` of a file, or None when it does not exist.

    Both halves, not just mtime: a filesystem with coarse timestamps and
    a same-second rewrite would otherwise look unchanged.
    """
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def _parse_iso(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None
