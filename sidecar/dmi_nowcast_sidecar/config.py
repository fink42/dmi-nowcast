"""Sidecar configuration.

Loaded from a YAML file (path in ``DMI_NOWCAST_CONFIG``, default
``./config.yaml``) and overridable via environment variables with the
prefix ``DMI_NOWCAST_`` and ``__`` as the nested-field separator —
e.g. ``DMI_NOWCAST_SERVER__PORT=9000`` overrides ``server.port``.

This module is intentionally self-contained: it does no I/O until
:func:`load_config` is called, so tests can construct ``Config`` objects
directly without touching the filesystem.
"""
from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

import yaml
from dmi_nowcast_core.dense_flow import (
    DEFAULT_CONFIDENCE_PERCENTILE,
    DEFAULT_CONFIDENCE_WINDOW_PX,
    DEFAULT_FLOW_VARIANT,
    DEFAULT_TEXTURE_PERCENTILE,
)
from dmi_nowcast_core.metobs import DEFAULT_BASE_URL as METOBS_DEFAULT_BASE_URL
from dmi_nowcast_core import postprocess as core_postprocess
from dmi_nowcast_core.push_rules import (
    DEFAULT_ALLCLEAR_ENABLED,
    DEFAULT_ALLCLEAR_READINGS,
    DEFAULT_PERSISTENCE_OBS,
    DEFAULT_REARM_AFTER_MIN,
)
from dmi_nowcast_core.variants import (
    SUPPORT_THRESHOLD_MM_H,
    check_forecast_variant,
)
from dmi_nowcast_core.warning_score import (
    DEFAULT_DRY_MIN,
    DEFAULT_ONSET_MIN_MM,
)
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class HomeConfig(BaseModel):
    """The geographic point we're nowcasting for.

    ``radius_km`` is the disc over which the integration samples max/mean/
    P90 rain rate — 1 km matches the radar's effective resolution.
    """
    lat: Annotated[float, Field(ge=-90, le=90)]
    lon: Annotated[float, Field(ge=-180, le=180)]
    radius_km: Annotated[float, Field(gt=0, le=20)] = 1.0


class PollConfig(BaseModel):
    """When the radar cycle runs.

    ``interval_min`` ± ``jitter_sec`` is the plain cadence. With
    ``follow_publication`` the cycle instead runs at ``publication_offsets_sec``
    past every whole ten minutes (UTC), the moments DMI is known to publish.

    Measured on 8,195 full-range images over 57 days, July to December
    2026: a quarter appear 12:01-12:30 after image time and nearly all the
    rest 13:03-13:40, so the publication second sits at 2:0x or 3:0x past
    a ten-minute mark. Against those images the default offsets find a new
    one after 5 s on average (median 2 s), a 2 min ± 30 s interval after 69 s.

    A run is skipped while the image already in service is the newest that
    can exist; the last offset always runs, so ``state.json`` keeps a fresh
    clock and an unusual publication is still found within ten minutes.
    """

    interval_min: Annotated[int, Field(ge=1, le=60)] = 5
    jitter_sec: Annotated[int, Field(ge=0, le=120)] = 30
    follow_publication: bool = False
    publication_offsets_sec: list[Annotated[int, Field(ge=0, lt=600)]] = Field(
        default_factory=lambda: [
            125, 131, 186, 191, 197, 205, 215, 230, 300, 420, 540,
        ],
        min_length=1,
    )


class DmiConfig(BaseModel):
    """DMI Open Data API settings.

    ``scan_type`` filters the composite collection server-side. DMI
    interleaves two products — **fullRange** at minutes :x0 and doppler at
    :x5 — and doppler covers only ~40% of fullRange's area while seeing
    ~25% more echo within the joint area, so mixing them alternates the
    input between materially different views (website Phase B plan,
    addendum 2026-08-29). The runtime is fullRange-only by decision; the
    ``Literal`` makes that non-configurable while keeping the setting
    visible where the calibration corpus builder derives its parity
    settings from (plan §B0/§C1: corpus settings derive from runtime
    config — this field IS the runtime scan type).
    """
    base_url: str = "https://opendataapi.dmi.dk/v1/radardata"
    user_agent: str = "dmi-nowcast-sidecar/0.1"
    scan_type: Literal["fullRange"] = "fullRange"


class StepsConfig(BaseModel):
    """STEPS ensemble settings (website Phase A plan §A0).

    ``enabled`` gates the per-cycle ensemble; when off — or when the run
    fails — the cycle emits exactly the deterministic-only state (the new
    ensemble fields stay at their None/0 defaults). ``downsample_factor``
    stride-slices the national grid before STEPS: ×4 turns 1728×1984 @
    500 m into 432×496 @ ~2 km effective, cutting a ~2 min run to ~6 s on
    dev hardware while staying finer than the radar's true resolution.

    ``horizon_min`` is the STEPS horizon measured from **radar-frame
    time**, not from now — the ensemble's timesteps count from the frame,
    while every served lead counts from the moment the answer is read. It
    must therefore cover the longest served lead PLUS the frame age at
    compute time: DMI publishes a composite ~12 min after its timestamp
    and the poll adds up to one interval on top, so the live frame age is
    14–18 min and can reach ~30 min after a missed publication. 90 = the
    60 min longest served lead + ~30 min of frame age; at 60 the horizon
    from now collapsed to ~43 min, P(≤45) and P(≤60) clamped onto the same
    final timestep, and no ETA beyond ~43 min could exist. The step count
    follows from the measured frame spacing —
    ``ceil(horizon_min / timestep_min)`` — so raising this raises STEPS
    cost roughly linearly (9 steps instead of 6 at the 10-min cadence).
    """
    enabled: bool = True
    # 16 is what the VM has run since Phase A (verified 2026-09-08); the code
    # default now says so, so a replay or corpus launched without an explicit
    # size scores the ensemble that is actually served.
    ensemble_size: Annotated[int, Field(ge=4, le=64)] = 16
    n_cascade_levels: Annotated[int, Field(ge=4, le=8)] = 6
    downsample_factor: Annotated[int, Field(ge=1, le=8)] = 4
    horizon_min: Annotated[int, Field(ge=30, le=180)] = 90


class NationalConfig(BaseModel):
    """National grid products + artifacts (website Phase A plan §A1/§A2).

    ``enabled`` gates the ×4 product grids (probability/ETA/intensity,
    reduced from the STEPS ensemble — so it needs ``steps.enabled`` to have
    any effect) and their artifact writing under ``data_dir/nowcast/``.
    ``leads_min`` are the probability-grid leads; ``keep_cycles`` is the
    artifact retention (decided: 24 ≈ 2 h at the 5-min cadence).
    """
    enabled: bool = True
    leads_min: list[int] = Field(default_factory=lambda: [10, 20, 30, 45, 60])
    keep_cycles: Annotated[int, Field(ge=1, le=288)] = 24

    @field_validator("leads_min")
    @classmethod
    def _national_leads_valid(cls, v: list[int]) -> list[int]:
        if not v or v != sorted(v) or any(lead <= 0 or lead > 180 for lead in v):
            raise ValueError("national leads_min must be ascending, in (0, 180]")
        return v


class ForecastConfig(BaseModel):
    leads_min: list[int] = Field(default_factory=lambda: [5, 10, 15, 20, 25, 30, 45, 60])
    method: Literal["farneback", "tvl1", "mean-motion"] = "farneback"
    steps: StepsConfig = Field(default_factory=StepsConfig)
    national: NationalConfig = Field(default_factory=NationalConfig)
    # What counts as "rain" for raining_now and the rain_incoming warning.
    # ``rain_threshold_mm_h`` is the rain rate that must be reached over the home
    # disc; ``detection_stat`` is which disc statistic to test. ``p90`` is robust
    # to a single hot clutter/virga pixel (the DMI composite is column-max, so
    # faint echoes aloft over-read) — ``max`` over-warns, ``mean`` is strictest.
    # 0.5 mm/h ≈ 18 dBZ (genuine light rain), well above the ~7 dBZ that 0.1 hit.
    rain_threshold_mm_h: Annotated[float, Field(gt=0, le=50)] = 0.5
    detection_stat: Literal["max", "p90", "mean"] = "p90"

    # H-F hotfix (2026-09-08). How ``dense_flow.complete_flow`` treats the
    # ON-echo part of the field. ``bulk`` is the pre-hotfix behaviour: the
    # estimate is kept wherever it rains, and only the dry surroundings are
    # relaxed toward the rain-weighted bulk vector. ``confidence`` also
    # relaxes on-echo pixels whose local gradient energy says the estimator
    # had nothing to track, and relaxes toward a bulk taken from the
    # high-texture pixels only.
    #
    # Why the default is ``confidence``: on the 2026-09-08 17:40Z cycle,
    # 55 % of the wet pixels in a 160 km box around Odense carried
    # < 5 km/h under ``bulk`` while the shield moved at 25-28 km/h, and the
    # rain-weighted bulk was itself dragged to 15-17 km/h. Full evidence
    # and the variant CSI table: ``archive/flow_stall_20260908/README.md``
    # (private repo), plan section H-F / DECIDE-9.
    #
    # These four values join the calibration corpus's settings hash, so a
    # corpus built under one policy is refused under another.
    flow_completion: Literal["bulk", "confidence"] = "confidence"
    # Box-mean window of the gradient-energy measure, in native pixels.
    # Matched to Farnebäck's own ``winsize=31``: the question is whether
    # the ESTIMATOR's window held anything to match.
    flow_confidence_window_px: Annotated[int, Field(ge=3, le=201)] = 31
    # Percentile of on-echo energy at which the on-echo weight saturates
    # at 1 (keep the measured vector); 0 energy takes the bulk outright.
    flow_confidence_percentile: Annotated[float, Field(ge=0.0, le=100.0)] = 40.0
    # Percentile of on-echo energy a pixel must reach to vote in the
    # robust (median) bulk vector.
    flow_texture_percentile: Annotated[float, Field(ge=0.0, le=100.0)] = 60.0

    # H4 (2026-09-13). WHICH motion estimator the cycle runs, by name in
    # ``dmi_nowcast_core.variants`` — the registry the Layer A harness
    # (``scripts/persistence_vs_advection.py --variant``) screens candidates
    # on. ``production`` is the served Farnebäck path and is byte-identical
    # to the pre-H4 cycle; any other registered name hands the whole
    # estimate → complete → sanitise sequence to that entry, and the field
    # is bit-for-bit the one Layer A scored, which is what makes a Layer A
    # result transferable to the service at all.
    #
    # Cost, measured on the native 1728x1984 grid: the ``lucaskanade``
    # estimate adds ~3.5 s and ~390 MB per cycle (``flow_ms`` in the
    # cycle_ok log goes from ~2.0 s to ~5.6 s, that being the whole
    # estimate → complete → sanitise sequence). Affordable beside STEPS,
    # which is seconds; not affordable twice over, so nothing else in the
    # cycle may estimate a second field.
    #
    # Refused: ``oracle`` (it reads the frame AFTER the one being forecast)
    # and ``median3`` (it needs four frames the cycle does not keep). The
    # validator lists what is usable.
    #
    # ROLLBACK: set this back to ``production``. It is independent of
    # ``flow_completion``, which stays the H-F rollback knob.
    flow_variant: str = DEFAULT_FLOW_VARIANT

    # Review R4b (2026-09-27). Which interpolator the deterministic
    # native-grid advection (the per-lead forecast series, overlays, the
    # loop render's fields and lead 0 of the point series) runs on:
    # ``cv2`` is the same midpoint scheme through ``cv2.remap`` in float32,
    # ~9x faster than ``scipy`` (map_coordinates, float64) and NOT
    # bit-identical — values move by hundredths of a mm/h (p99.9 |d| ~0.02
    # mm/h, wet/dry agreement at 0.5 mm/h 99.99 %). Gated on a 30-day
    # paired replay before it became the default; see
    # ``dmi_nowcast_core.advect``. The STEPS ensemble is unaffected.
    #
    # ROLLBACK: set it to ``scipy`` and restart.
    advection_backend: Literal["scipy", "cv2"] = "cv2"

    @field_validator("flow_variant")
    @classmethod
    def _flow_variant_registered(cls, v: str) -> str:
        """Fail at load, not at the first cycle.

        The registry is the authority on the spelling AND on which entries
        can produce a forecast at all; ``check_forecast_variant``'s message
        lists the usable names. A typo here would otherwise surface as a
        cycle exception every five minutes.
        """
        return check_forecast_variant(v)

    @model_validator(mode="after")
    def _flow_variant_owns_its_completion(self) -> "ForecastConfig":
        """A variant completes its own field, so the knobs must not conflict.

        A registry entry hardcodes the served completion settings (see
        ``variants.SUPPORT_THRESHOLD_MM_H`` and
        ``flow_variants._completed``) precisely so that two Layer A
        candidates differ in the estimator and in nothing else. That makes
        ``flow_variant: lucaskanade`` + ``flow_completion: bulk`` an
        unsatisfiable request rather than a combination — and
        ``dense_flow.estimate_motion`` refuses it. Catching it here turns a
        five-minutely cycle failure into a startup failure with a fix in it.
        """
        if self.flow_variant == DEFAULT_FLOW_VARIANT:
            return self
        conflicts = [
            f"{name}={asked!r} (the variant applies {fixed!r})"
            for name, asked, fixed in (
                ("flow_completion", self.flow_completion, "confidence"),
                ("rain_threshold_mm_h", self.rain_threshold_mm_h,
                 SUPPORT_THRESHOLD_MM_H),
                ("flow_confidence_window_px", self.flow_confidence_window_px,
                 DEFAULT_CONFIDENCE_WINDOW_PX),
                ("flow_confidence_percentile", self.flow_confidence_percentile,
                 DEFAULT_CONFIDENCE_PERCENTILE),
                ("flow_texture_percentile", self.flow_texture_percentile,
                 DEFAULT_TEXTURE_PERCENTILE),
            )
            if asked != fixed
        ]
        if conflicts:
            raise ValueError(
                f"forecast.flow_variant={self.flow_variant!r} completes its "
                "own field, so these cannot be overridden: "
                + "; ".join(conflicts)
                + f". Leave them at their defaults, or set flow_variant to "
                f"{DEFAULT_FLOW_VARIANT!r}."
            )
        return self

    @field_validator("leads_min")
    @classmethod
    def _leads_sorted(cls, v: list[int]) -> list[int]:
        if not v:
            raise ValueError("leads_min must not be empty")
        if any(x <= 0 or x > 180 for x in v):
            raise ValueError("leads_min entries must be in (0, 180]")
        if v != sorted(v):
            raise ValueError("leads_min must be sorted ascending")
        return v


class CalibrationConfig(BaseModel):
    # Legacy home-point curves for the binary deterministic forecast
    # (``p_calibrated`` — the HA contract). Untouched by Phase B.
    curves_path: Path = Path("./calibration_curves.json")
    # Pooled national curves fitted on ensemble exceedance fractions
    # (website Phase B plan §B4). Same JSON format as the legacy file;
    # missing/corrupt → raw fractions with ``calibrated: false``, exactly
    # the pre-B4 behaviour. Loaded once at startup, alongside the legacy
    # curves, so calibrate.sh's restart-to-pick-up flow covers both.
    national_curves_path: Path = Path("/var/lib/dmi-nowcast/national_curves.json")


class LightningConfig(BaseModel):
    """Blitzortung lightning-ETA settings (see dmi_nowcast_core.lightning).

    Strikes are POSTed to ``/lightning/strikes`` by HA and held in a rolling
    in-memory buffer; ``/lightning/eta`` estimates when the threatening cell's
    leading edge reaches each ring of a queried target point.
    """
    enabled: bool = True
    buffer_window_min: Annotated[int, Field(ge=5, le=120)] = 30
    # Rings (km) to report ETAs for. Default: imminent (3 km) + early (10 km).
    rings_km: list[float] = Field(default_factory=lambda: [3.0, 10.0])
    min_strikes: Annotated[int, Field(ge=1, le=100)] = 6
    cluster_eps_km: Annotated[float, Field(gt=0, le=100)] = 15.0
    relevance_radius_km: Annotated[float, Field(gt=0, le=300)] = 60.0
    leading_edge_recent_min: Annotated[float, Field(gt=0, le=60)] = 5.0
    min_closing_kmh: Annotated[float, Field(ge=0, le=200)] = 5.0
    min_fit_span_min: Annotated[float, Field(ge=0, le=60)] = 3.0
    # Hard cap on buffered strikes (memory guard).
    max_buffer: Annotated[int, Field(ge=100, le=50000)] = 2000
    # Cross-cycle EMA smoothing of the ETA (closing speed + leading edge), per
    # target. Damps the whipsaw from refitting sparse strikes each cycle.
    # Applied only to /lightning/eta (sensors/alerts); the debug map stays raw.
    smoothing_enabled: bool = True
    smoothing_tau_min: Annotated[float, Field(ge=0, le=60)] = 3.0    # EMA time constant
    smoothing_max_gap_min: Annotated[float, Field(ge=1, le=120)] = 10.0  # reset if older
    # Persist every received strike to an append-only NDJSON archive (one file
    # per UTC day) for backtesting/calibration — self-archived ground truth,
    # since Blitzortung's own archive is participant-gated/non-redistributable.
    archive_enabled: bool = True
    archive_dir: Path = Path("/var/lib/dmi-nowcast-corpus/strikes")


class StationObsConfig(BaseModel):
    """DMI metObs rain-gauge polling (Phase F, F1).

    Gauge truth for the benchmark: every ``interval_min`` the service
    re-reads the last ``lookback_min`` of each parameter and merges it
    into ``storage.corpus_dir``'s ``stations/obs/`` day files. The
    lookback deliberately overlaps several intervals — DMI backfills late
    station reports, and the store dedupes on
    ``(station_id, observed_utc, parameter_id)``, so re-reading a slot is
    free and a missed cycle heals itself.

    The poll is aligned to the slot grid at ``poll_offset_sec`` (review
    R5); see :mod:`dmi_nowcast_sidecar.station_obs`.

    **Off by default.** Two deployments turn it on, for two different
    reasons (see ``Config._station_obs_not_public``):

    - the LAN instance leaves ``store_dir`` null and writes into the
      corpus archive it owns. That archive is the benchmark's ground truth
      and nothing ever prunes it.
    - the public instance (v2, S5) owns no corpus and sets ``store_dir``
      to a directory on its own data volume. There the store is not an
      archive but a working set: the cycle's post-processing model reads
      the neighbour-gauge (``ng_*``) columns out of it every frame, at a
      visibility horizon of ``now − postprocess.gauge_lag_min``, so the
      readings have to be local and minutes old — which an hourly
      ``sync`` of somebody else's parquet would not be. ``retention_days``
      is what keeps that store small.

    Nothing about this feature is served over HTTP — it only writes to a
    volume this process reads back itself.

    ``api_key`` is optional and normally ``null``: DMI stopped requiring
    keys on ``opendataapi.dmi.dk`` on 2025-12-02. Fair use still applies,
    which the 10-minute cadence over a 40-minute window satisfies with
    room to spare: one request per parameter per poll — 12 an hour under
    the two defaults, against a limit of 500 per 5 seconds.

    Gauge data is DMI Open Data, licence CC BY 4.0.
    """

    enabled: bool = False
    interval_min: Annotated[int, Field(ge=1, le=180)] = 10
    #: Where in each interval the poll fires (review R5): seconds after an
    #: interval boundary, i.e. after a 10-minute slot ends. 510 = 8 min
    #: 30 s — after DMI has published the slot (p90 1.6 min) and before the
    #: first cycle allowed to read it (slot end + ``gauge_lag_min``, 10).
    #: Keep it below ``postprocess.gauge_lag_min`` × 60. Only honoured when
    #: ``interval_min`` divides the hour; otherwise the poll free-runs.
    poll_offset_sec: Annotated[int, Field(ge=0, le=3599)] = 510
    # Must exceed interval_min, or a cycle that slips leaves a hole no
    # later poll ever revisits.
    lookback_min: Annotated[int, Field(ge=10, le=1440)] = 40
    #: Root of the ``StationObsStore`` the poller writes. ``None`` — the
    #: private instance — means ``storage.corpus_dir``, kept for ever. Set
    #: it and the poller writes there and prunes instead, which is the one
    #: configuration a public instance may poll under.
    store_dir: Path | None = None
    #: How much history the bounded store keeps. **Only honoured with
    #: ``store_dir`` set**: the corpus archive is never pruned.
    #:
    #: Pruning deletes whole files, never rows: a day file once its day
    #: ended before the cutoff (review R5), and a pre-R5 month file once
    #: its month did. So the retained window is this many days rounded up
    #: to whole days (whole months for a month file left from before R5),
    #: against the 6 hours the features read.
    retention_days: Annotated[int, Field(ge=1, le=3650)] = 7
    parameters: list[str] = Field(
        default_factory=lambda: ["precip_past10min", "precip_dur_past10min"],
    )
    base_url: str = METOBS_DEFAULT_BASE_URL
    api_key: str | None = None

    @field_validator("parameters")
    @classmethod
    def _parameters_valid(cls, v: list[str]) -> list[str]:
        out = [p.strip() for p in v]
        if not out or any(not p for p in out):
            raise ValueError("station_obs parameters must be non-empty parameterIds")
        if len(set(out)) != len(out):
            raise ValueError("station_obs parameters must be unique")
        return out

    @model_validator(mode="after")
    def _lookback_covers_interval(self) -> "StationObsConfig":
        if self.lookback_min < self.interval_min:
            raise ValueError(
                "station_obs lookback_min must be >= interval_min, or a slipped "
                "poll leaves a permanent gap in the gauge archive",
            )
        return self


class PostprocessConfig(BaseModel):
    """How the cycle computes the post-processing FEATURES (v2, 2026-09-16).

    Not about the model — that is ``push.postprocess_path`` and
    ``push.probability_source``, and stays there. This is about the one
    input the feature row cannot derive from the radar: the station's own
    gauge, which reaches the store some minutes after the slot it
    describes ends.

    ``gauge_lag_min`` is the contract between this service and the offline
    replay. The replay hides every slot that ended later than
    ``decision instant − gauge_lag_min``, so the model is fitted on what a
    cycle can actually read; if the live service then reads *fresher*
    slots than that, it scores rows the model has never seen. Change it in
    one place and re-replay, never in one place alone.

    Measured 2026-09-16 from the API's own ``created`` stamps (15,184
    slots, 105 DK stations): a slot is published 1.5 min after it ends at
    the median, 1.6 at p90, 21.6 at p99. The gauge poller runs every
    10 minutes, so one poll interval is the honest floor.

    The two ``gauge_*_dir``/``_file`` keys say WHERE the cycle reads that
    gauge archive and its station catalogue. Both default to the private
    instance's own answers, so setting neither is what the LAN config has
    always meant; the public instance (v2, S5) points them at the bounded
    store its own poller fills and at the catalogue ``sync`` copied over
    (see :func:`~dmi_nowcast_sidecar.gauge_history.build_gauge_history`,
    which is the one place the fallback chain lives).
    """

    #: Minutes a gauge slot must be behind the decision instant to count.
    gauge_lag_min: Annotated[float, Field(ge=0.0, le=180.0)] = (
        core_postprocess.DEFAULT_GAUGE_LAG_MIN
    )
    #: Read the gauge block at all. Off leaves the ``g_*`` columns null,
    #: which is what they are at every point that is not a gauge anyway —
    #: the escape hatch if the store read ever costs a cycle.
    gauge_features: bool = True
    #: Root of the ``StationObsStore`` the cycle reads. ``None`` resolves
    #: to ``station_obs.store_dir`` and then to ``storage.corpus_dir``, so
    #: the instance that polls reads the store it just wrote without
    #: naming the directory twice. Only set this to read a store neither
    #: of those names.
    gauge_store_dir: Path | None = None
    #: The version-2 station points file the coordinate → gauge map and the
    #: ``ng_*`` geometry are built from. ``None`` resolves to
    #: ``station_eval.points_file``, which only the private instance has;
    #: the public instance receives the catalogue through ``sync.files``
    #: and names the copy here. Read once per process and re-tried every
    #: cycle until it exists, so the first ``sync`` is picked up without a
    #: restart; a catalogue REPLACED after it loaded takes one — it names
    #: DMI's gauges and changes about never.
    gauge_points_file: Path | None = None


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: Annotated[int, Field(ge=1, le=65535)] = 8081
    # Optional shared secret. When None, write endpoints are open
    # (LAN-trust). When set, write endpoints require Bearer auth.
    api_key: str | None = None
    # Pretty (dev) vs JSON (prod) logs.
    log_format: Literal["pretty", "json"] = "pretty"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    # Public service mode (website Phase C plan §P1). False keeps the
    # LAN instance exactly as it is. True turns the process into the
    # internet-facing instance: only the static frontend, /healthz,
    # /nowcast/* and /forecast are reachable — every other route
    # (``/state.json``, ``/frames/*``, ``/lightning/*``, the archive
    # dashboards, /docs) answers 404 unless a valid ``api_key`` bearer
    # accompanies the request. See ``app.py``'s docstring for the gate.
    # It also skips the home-crop rendering + OSM basemap fetch in the
    # cycle, since both only feed hidden endpoints.
    public_mode: bool = False
    # Directory of a built static frontend (SvelteKit ``build/``) served
    # at ``/`` with SPA fallback semantics. None (default) serves no
    # frontend at all — the LAN instance is API-only.
    frontend_dir: Path | None = None


class StorageConfig(BaseModel):
    data_dir: Path = Path("/var/lib/dmi-nowcast")
    # LRU eviction cap on the working cache (data_dir/composites). The cache
    # only needs the last ~hour of frames; the persistent record lives in the
    # corpus archive below. Default 500 MB ≈ ~21 days of frames at ~80 KB.
    working_cache_max_bytes: Annotated[int, Field(ge=10 * 1024 * 1024)] = (
        500 * 1024 * 1024
    )
    # Persistent corpus archive. When
    # set, every fetched composite is copied here in addition to the working
    # cache. Use a host bind-mount in compose so the archive survives
    # `docker compose down -v`. ``None`` disables archiving.
    corpus_dir: Path | None = Path("/var/lib/dmi-nowcast-corpus")


# 24-hour ``HH:MM`` wall-clock strings (quiet hours). Local time in the
# subscriber's own zone — never UTC, never a datetime.
_HHMM_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


class PushConfig(BaseModel):
    """Web Push notifications (website Phase D).

    Off by default: the LAN instance has Home Assistant for alerting and
    needs none of this. Turning it on makes the process hold a VAPID
    private key and a SQLite table of browser push subscriptions, both
    under ``storage.data_dir/push/`` unless overridden.

    The stored row is deliberately minimal — endpoint, keys, a point, the
    alert preferences and the per-subscription state machine. No email, no
    name, no IP address, nothing that identifies a person beyond the
    coordinate they asked to be warned about.
    """

    enabled: bool = False
    # VAPID identity. The private key PEM lives in the data volume and is
    # auto-generated (mode 0600) on first start when enabled and missing.
    # None → ``<storage.data_dir>/push/vapid_private.pem``; resolved by
    # ``push.paths.resolved_key_path`` (this model does not know storage).
    vapid_private_key_file: Path | None = None
    # The VAPID ``sub`` claim push services see: an operator contact, either
    # ``mailto:...`` or ``https://...``. Required when enabled — push
    # services may reject or rate-limit a JWT without a usable contact.
    vapid_subject: str | None = None
    # SQLite subscription store. None → ``<storage.data_dir>/push/
    # subscriptions.sqlite`` (``push.paths.resolved_db_path``).
    db_path: Path | None = None
    # The fitted horizon -> threshold table (Phase G), as written by the
    # nightly sweep and read by ``push.thresholds.ThresholdTable``.
    # None -> ``<storage.data_dir>/push_thresholds.json``; resolved by
    # ``push.paths.resolved_thresholds_path``. A missing or unreadable
    # table is not an error: every lead falls back to
    # ``push_thresholds.DEFAULT_FALLBACK_THRESHOLD_PCT``.
    thresholds_path: Path | None = None
    # The fitted post-processing model (Phase H, H-P), written by the
    # nightly refit and read by ``push.postprocess.PostprocessTable``.
    # None -> ``<storage.data_dir>/postprocess.json``; resolved by
    # ``push.paths.resolved_postprocess_path``. A missing or unreadable
    # model is not an error: every observation falls back to the served
    # curve-calibrated probability, which is the rule that shipped.
    postprocess_path: Path | None = None
    # The onset-target model (S11): P(rain STARTS within the lead), read
    # by the push rule's AND half only — never shown on the site. None ->
    # ``<storage.data_dir>/postprocess_push.json``; resolved by
    # ``push.paths.resolved_onset_model_path``. Missing or unusable: every
    # lead falls back to the single-threshold rule, logged once.
    onset_model_path: Path | None = None
    # WHICH probability the decision rule compares against the threshold.
    # ``postprocess`` is the gauge-trained model (ΔBSS +0.14…+0.19 at the
    # gauges, ΔF1 +0.03…+0.06 on the warning rule -- see
    # ``archive/l3_and_postprocess_20260911/``), falling back per
    # observation to the curve whenever the model has nothing to say.
    # ``curve`` is the pre-H-P behaviour, bit for bit, and is the
    # rollback: one key, no redeploy of anything else.
    #
    # The website is deliberately NOT affected either way. It keeps
    # showing the curve-calibrated number, which is what the reliability
    # diagrams and the quality report are written about.
    probability_source: Literal["postprocess", "curve"] = "postprocess"
    # Offered lead times are the national probability leads at or beyond
    # this. Below ~20 min a browser notification arrives too late to act on.
    min_lead_min: Annotated[int, Field(ge=0, le=180)] = 20
    # The horizons the subscribe form offers — the ONE knob a subscriber
    # has (Phase G). None derives them the way this shipped before the
    # fitted table existed: every national probability lead at or above
    # ``min_lead_min``. An explicit list must be a subset of
    # ``forecast.national.leads_min`` (checked on the whole Config): a
    # horizon the grids do not carry could be chosen and then never
    # evaluated.
    lead_options: list[int] | None = None
    # The allowed range and default of the hidden ``threshold_pct``
    # OVERRIDE. The subscribe API still accepts an explicit percent — for
    # an operator, a test row, a subscriber the fitted table does not suit
    # — and these bound it. They are no longer offered as a choice in the
    # UI: with the table in service a subscription that sends no
    # ``threshold_pct`` is the normal case, and the horizon decides.
    threshold_options_pct: list[int] = Field(default_factory=lambda: [40, 60, 80])
    default_threshold_pct: Annotated[int, Field(ge=1, le=99)] = 60
    default_lead_min: Annotated[int, Field(ge=1, le=180)] = 30
    default_quiet_start: str = "22:00"
    default_quiet_end: str = "07:00"
    # Hard cap on stored subscriptions. The fan-out is sequential and runs
    # inside the 5-minute cycle, so the cap is a latency budget as much as
    # a storage one.
    max_subscriptions: Annotated[int, Field(ge=1, le=100_000)] = 200
    # SSRF guard: the service POSTs to whatever URL a browser hands it, from
    # a VM that can see the LAN. Only these push services are reachable.
    allowed_endpoint_host_suffixes: list[str] = Field(
        default_factory=lambda: [
            "fcm.googleapis.com",
            "updates.push.services.mozilla.com",
            "push.services.mozilla.com",
            "web.push.apple.com",
            "notify.windows.com",
        ],
    )
    # Web Push TTL: how long the push service holds an undelivered message.
    # 15 min — a rain warning that arrives later than that is noise.
    ttl_s: Annotated[int, Field(ge=0, le=86_400)] = 900
    # Wall-clock budget for one cycle's sequential fan-out. Anything still
    # queued when it expires is dropped (and counted), never allowed to
    # delay the next cycle.
    fanout_budget_s: Annotated[float, Field(gt=0, le=300)] = 20.0
    # Concurrent sends within that budget (one keep-alive session per push
    # host, shared by these workers).
    fanout_workers: Annotated[int, Field(ge=1, le=64)] = 8
    # Abuse limits on the /api/push/* routes. A request body larger than
    # ``max_request_bytes`` is answered 413 before any JSON parsing (a real
    # subscribe body is well under 2 KB). ``rate_limit_per_min`` is an
    # in-process token bucket per client (``CF-Connecting-IP`` when
    # present, else the peer address) over subscribe / unsubscribe / test:
    # that many requests of burst, refilled at that many per minute; 0
    # turns it off. 429 with ``Retry-After`` when empty.
    max_request_bytes: Annotated[int, Field(ge=1024, le=1_048_576)] = 16_384
    rate_limit_per_min: Annotated[int, Field(ge=0, le=10_000)] = 10
    # Garbage collection of dead subscriptions (``push.store.record_send``):
    # a row is deleted after ``gc_max_failures`` consecutive NON-transient
    # send failures (any 4xx or 3xx except 408/429; a 404/410 deletes the
    # row at once), or when every delivery attempt for ``gc_stale_days``
    # has failed. A row nobody tried to send to is never collected.
    gc_max_failures: Annotated[int, Field(ge=1, le=100)] = 5
    gc_stale_days: Annotated[float, Field(gt=0, le=365)] = 14.0
    # Decision-engine rules (see ``push.engine``): how long a notified
    # subscription stays disarmed, and how many consecutive observations
    # above threshold are required before firing.
    #
    # THE ONLY place either number may be overridden. Every consumer that
    # replays the rule — the station scoreboard, the quality page's
    # served-rule hook, the nightly threshold fit, the manual fit script —
    # reads it from here rather than carrying its own, and the defaults
    # come from ``dmi_nowcast_core.push_rules`` (one observation since
    # DECIDE-14, 2026-09-13; the F1 evidence is in that module).
    rearm_after_min: Annotated[int, Field(ge=0, le=1440)] = DEFAULT_REARM_AFTER_MIN
    persistence_obs: Annotated[int, Field(ge=1, le=10)] = DEFAULT_PERSISTENCE_OBS
    # The all-clear: after a push, this many consecutive observations with
    # P(rain) below the lead's single threshold, before the re-arm and
    # before any rain at the point, send ONE silent "rain no longer
    # expected" that replaces the warning on the device. The only override
    # of the ``dmi_nowcast_core.push_rules`` defaults (on, two readings —
    # the replay's evidence is in that module).
    allclear_enabled: bool = DEFAULT_ALLCLEAR_ENABLED
    allclear_readings: Annotated[int, Field(ge=1, le=10)] = DEFAULT_ALLCLEAR_READINGS

    @field_validator("threshold_options_pct")
    @classmethod
    def _thresholds_valid(cls, v: list[int]) -> list[int]:
        if not v or v != sorted(v) or len(set(v)) != len(v):
            raise ValueError(
                "push threshold_options_pct must be ascending and unique",
            )
        if any(p <= 0 or p >= 100 for p in v):
            raise ValueError("push threshold_options_pct entries must be in (0, 100)")
        return v

    @field_validator("lead_options")
    @classmethod
    def _lead_options_valid(cls, v: list[int] | None) -> list[int] | None:
        if v is None:
            return None
        if not v or v != sorted(v) or len(set(v)) != len(v):
            raise ValueError("push lead_options must be ascending and unique")
        if any(lead <= 0 or lead > 180 for lead in v):
            raise ValueError("push lead_options entries must be in (0, 180]")
        return v

    @field_validator("default_quiet_start", "default_quiet_end")
    @classmethod
    def _quiet_hhmm(cls, v: str) -> str:
        if not _HHMM_RE.match(v):
            raise ValueError("push quiet hours must be 24-hour 'HH:MM' strings")
        return v

    @field_validator("allowed_endpoint_host_suffixes")
    @classmethod
    def _suffixes_valid(cls, v: list[str]) -> list[str]:
        out = [s.strip().lower().strip(".") for s in v]
        if any(not s or "/" in s for s in out):
            raise ValueError(
                "push allowed_endpoint_host_suffixes must be bare host suffixes",
            )
        return out

    @model_validator(mode="after")
    def _coherent(self) -> "PushConfig":
        if self.vapid_subject is not None:
            subject = self.vapid_subject.strip()
            if not (subject.startswith("mailto:") or subject.startswith("https:")):
                raise ValueError(
                    "push vapid_subject must be a 'mailto:' or 'https:' URI",
                )
        if self.enabled and not self.vapid_subject:
            raise ValueError(
                "push.enabled requires push.vapid_subject "
                "(a 'mailto:' or 'https:' operator contact)",
            )
        if self.default_threshold_pct not in self.threshold_options_pct:
            raise ValueError(
                "push default_threshold_pct must be one of threshold_options_pct",
            )
        if self.default_lead_min < self.min_lead_min:
            raise ValueError("push default_lead_min must be >= push min_lead_min")
        if self.lead_options is not None:
            if any(lead < self.min_lead_min for lead in self.lead_options):
                raise ValueError(
                    "push lead_options entries must be >= push min_lead_min",
                )
            if self.default_lead_min not in self.lead_options:
                raise ValueError(
                    "push default_lead_min must be one of push lead_options",
                )
        return self


class StationEvalRules(BaseModel):
    """The virtual subscriber every gauge station gets (Phase F).

    Two fields, and both are about WHAT is being asked rather than about
    the timing of the answer: warn at 40 % probability of rain within 30
    minutes. ``threshold_pct`` is only the fallback — once a fitted table
    is in service the horizon's own pick decides.

    The rule's *timing* — the persistence streak and the re-arm — is NOT
    here. It lives in ``push.persistence_obs`` / ``push.rearm_after_min``
    (defaults from ``dmi_nowcast_core.push_rules``), which the scoreboard
    reads directly. Until 2026-09-13 this model carried its own pair, and
    they disagreed with the push engine's: the service required two
    observations and every measurement of it required one. A yaml that
    still sets either key here is refused below rather than silently
    ignored, because an ignored field is how the two drifted apart.
    """

    threshold_pct: Annotated[int, Field(ge=1, le=99)] = 40
    lead_min: Annotated[int, Field(ge=1, le=180)] = 30

    @model_validator(mode="before")
    @classmethod
    def _timing_lives_under_push(cls, data: object) -> object:
        if isinstance(data, dict):
            moved = [
                key for key in ("persistence_obs", "rearm_after_min")
                if key in data
            ]
            if moved:
                raise ValueError(
                    "station_eval.rules."
                    + "/".join(moved)
                    + " moved to push."
                    + "/push.".join(moved)
                    + " (2026-09-13): the scoreboard and the push service "
                    "must replay one rule, so the persistence streak and "
                    "the re-arm window are configured once, under push. "
                    "Delete the key here; set it under push if the "
                    "default is not what you want.",
                )
        return data


class StationEvalConfig(BaseModel):
    """Per-cycle decision evaluation at the rain-gauge stations (Phase F).

    A measurement-grade scoreboard for the push rule: a virtual subscriber
    at every DMI gauge, evaluated by the same ``push.engine.evaluate`` the
    real subscriptions go through, appended to the corpus so the
    historical replay (``scripts/replay_warnings.py``) and the live record
    form one continuous table.

    Off by default and **private-instance only**: it writes to the corpus
    volume, which the public stack does not have, and it exists to measure
    the service rather than to serve anyone. The ``Config`` validator
    refuses ``enabled`` under ``server.public_mode``, and the step itself
    checks again at run time.
    """

    enabled: bool = False
    #: Station points file (``{"version": 2, "points": [...]}``) from
    #: ``scripts/build_station_points.py``. Required when enabled.
    points_file: Path | None = None
    rules: StationEvalRules = Field(default_factory=StationEvalRules)

    @model_validator(mode="after")
    def _coherent(self) -> "StationEvalConfig":
        if self.enabled and self.points_file is None:
            raise ValueError(
                "station_eval.enabled requires station_eval.points_file",
            )
        return self


#: 24-hour ``HH:MM`` UTC wall-clock, for the nightly report build.
_UTC_HHMM_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


class FitThresholdsConfig(BaseModel):
    """The nightly push-threshold fit (Phase G, G4).

    A step of the quality-report task, not a task of its own: it reads the
    same decision rows and the same gauge store the report already reads,
    and the report embeds the table it produces. Off by default, and
    private-instance only for the same reason the report is — the decision
    rows and the gauge store live on the corpus volume.

    The sweep is the expensive part (minutes, not seconds, over a season of
    rows at ~13 thresholds x 4 leads), which is why it runs once a night in
    the executor beside the report build and never on a request path.
    """

    enabled: bool = False
    #: Decision-row trees, later directories winning a ``(radar_ts,
    #: station_id)`` tie — the live ``station_eval`` rows over the replay's
    #: reconstruction. Empty disables the step as surely as ``enabled:
    #: false``: there is nothing to fit on.
    decisions_dirs: list[Path] = Field(default_factory=list)
    #: The optional radar self-consistency set (``--radar-decisions-dir``).
    radar_decisions_dir: Path | None = None
    #: Where the fitted table is written. None -> the file the service
    #: reads, ``push.thresholds_path`` (resolved), which is the whole
    #: point: the fit lands where the running process picks it up.
    thresholds_out: Path | None = None
    #: The horizons to fit. None -> the offered ``push.lead_options``.
    leads: list[int] | None = None
    #: The threshold grid, ``lo:hi[:step]`` or a comma-separated list.
    thresholds: str = "20:80:5"
    plateau_frac: Annotated[float, Field(gt=0.0, le=1.0)] = 0.95
    min_warnings: Annotated[int, Field(ge=0)] = 30
    min_useful_lead_min: Annotated[float, Field(ge=0.0)] = 5.0
    #: The gauge onset definition the fit scores against: a wet slot after
    #: this many known-dry minutes, delivering ``onset_min_mm`` over itself
    #: and the slot after it. The defaults are the shipped rule
    #: (``warning_score``); moving them re-asks the question, so a fitted
    #: table and the numbers on the quality page only compare against
    #: another fit under the same two.
    dry_min: Annotated[int, Field(ge=0)] = DEFAULT_DRY_MIN
    onset_min_mm: Annotated[float, Field(ge=0.0)] = DEFAULT_ONSET_MIN_MM
    #: Dead-gauge rule (``warning_score.dead_gauges``): a station known in
    #: at least this many gauge slots of the window and never once wet is a
    #: broken bucket and is excluded from the fit AND the quality report.
    #: Station 06080 (2026-09-08 product study) is why. ``0`` disables.
    min_known_slots: Annotated[int, Field(ge=0)] = 500
    #: Stability guard (``push_thresholds.apply_stability_guard``): a
    #: lead's served threshold moves only when the new pick is at least
    #: this many points away AND stands on ``min_warnings`` scored
    #: warnings. Otherwise the value already in service stays.
    min_delta_pct: Annotated[int, Field(ge=0, le=99)] = 5
    #: Processes over ``(lead, threshold)`` cells.
    workers: Annotated[int, Field(ge=1, le=64)] = 1


class FitPostprocessConfig(BaseModel):
    """The nightly post-processing refit (Phase H, H-P).

    A step of the quality-report task, ahead of the threshold fit, for the
    same reasons that one is a step: it reads the same decision rows and
    the same gauge store, and the threshold the service warns at has to be
    fitted on the probability the service decides with. Fit first, sweep
    second, report third.

    Private-instance only, by construction rather than by a flag: the fit
    needs gauge truth, and the gauge store is on the corpus volume the
    public stack does not have. The public instance receives the finished
    ``postprocess.json`` through ``sync`` and only ever serves it.

    The fit is on ALL rows — no leave-one-month-out. The out-of-fold
    evidence is the offline script's job
    (``scripts/fit_postprocess.py``, ``archive/l3_and_postprocess_20260911/``);
    running ten folds nightly would cost ten times the fit for a number
    nothing here gates on, on a VM whose batch budget is already shared
    with the threshold sweep.
    """

    enabled: bool = True
    #: Never refit; serve whatever is in the file and refit the thresholds
    #: on it. The manual override for "that model was installed on
    #: purpose". It is deliberately NOT the usual way to protect an
    #: offline artefact — ``postprocess_fit.refit_skip_reason`` recognises
    #: a tree kind, a different design and a random-point fit from the
    #: document itself and skips the refit without being told — but a model
    #: this job could have produced and must still not touch has no other
    #: switch. Unlike ``enabled: false`` it is visible: the nightly summary
    #: carries ``postprocess_skipped`` saying which model was left alone.
    hold: bool = False
    #: Decision-row trees to fit on. Empty -> ``fit_thresholds.decisions_dirs``,
    #: which is what makes the default correct: one set of rows, fitted on
    #: and swept over, replay first and the live scoreboard second.
    decisions_dirs: list[Path] = Field(default_factory=list)
    #: Ridge strength on the slopes (scikit-learn's 1/C). The intercept is
    #: never penalised. 1.0 is what the archived fit used.
    l2: Annotated[float, Field(ge=0.0)] = 1.0
    #: Where the fitted model is written. None -> the file the service
    #: reads, ``push.postprocess_path`` (resolved) — fitting into a file
    #: nothing loads would be a very well-documented no-op.
    out: Path | None = None
    # -- post-processing v2 -------------------------------------------------
    # Every default below is the model in service before this track, so a
    # config that says nothing about them refits exactly what it refitted
    # yesterday. ``sidecar/tests/test_postprocess_fit.py`` pins that.
    #: Which of the four arms to fit. A ``-shared`` kind is ONE model over
    #: every served lead with the lead in the design, which is the only
    #: way the 20-minute rows inform the 60-minute answer; the plain kinds
    #: are one model per lead.
    #:
    #: **Neither tree kind can be fitted here**: the image has no LightGBM
    #: by design (see ``dmi_nowcast_core.postprocess_trees``), so asking
    #: for one fails this step and leaves last night's model in service. A
    #: tree model reaches the service by being fitted offline in
    #: ``.venv-fit`` with ``scripts/fit_postprocess.py --model trees`` and
    #: installed (``sidecar/deploy/install_artifact.sh``) or synced in; the
    #: numpy evaluator that SERVES it is in the image. Once one is in
    #: service the nightly refit recognises it and stands down — see
    #: ``postprocess_fit.refit_skip_reason`` and ``hold`` above.
    model: Literal[
        "logistic", "logistic-shared", "trees", "trees-shared",
    ] = "logistic"
    #: ``"v1"`` is the 27 columns that shipped; ``"v2"`` is v1 plus every
    #: feature column the replay catalogue has grown, a spline basis on
    #: the columns whose effect bends, and the season interactions.
    design: Literal["v1", "v2"] = "v1"
    #: Learn a per-station intercept offset (its own, 10× stronger ridge),
    #: stored as a ``{station_id: offset}`` map and applied only at the
    #: stations the fit saw. A subscriber's own coordinate gets none.
    station_offsets: bool = False
    #: ``"pooled"`` is one recalibration curve per lead; ``"per-season"``
    #: is one per season, falling back to the pooled curve for a season
    #: with too few rows to fit one honestly.
    isotonic: Literal["pooled", "per-season"] = "pooled"


class GaugeReliabilityConfig(BaseModel):
    """The quality page's gauge reliability curve, from the decision rows.

    Phase H. The curve used to be the station calibration corpus scored
    against ``gauge_outcome``, which described the isotonic curve — and
    the site stopped serving the curve on 2026-09-11. This step scores the
    probability the site actually serves (``p_post_<lead>`` when
    ``push.probability_source`` is ``postprocess``, the curve column
    otherwise) against the same "gauge wet within L" outcome the
    benchmark's Layer B uses, off the same decision rows the threshold
    sweep and the nightly refit read.

    Nightly full build only: it is the corpus half of the document, and
    the hourly live refresh carries it over like every other reliability
    field. Private-instance only by construction — it needs the gauge
    store on the corpus volume.
    """

    enabled: bool = True
    #: Decision-row trees, later directories winning a ``(radar_ts,
    #: station_id)`` tie. Empty -> ``fit_thresholds.decisions_dirs``,
    #: which is the point: the page, the fitted model and the served
    #: thresholds all stand on one set of rows, or the three numbers on
    #: the page are about three different samples.
    decisions_dirs: list[Path] = Field(default_factory=list)
    #: The horizons to publish a curve for. None -> the threshold fit's
    #: leads, i.e. the horizons a subscriber can actually choose.
    leads: list[int] | None = None
    #: Score OUT-OF-FOLD predictions: for each (year, month) the whole
    #: two-stage fit is redone on the other months and applied to the
    #: held-out one. On by default and effectively mandatory — the nightly
    #: model is fitted on ALL rows, so binning its own predictions against
    #: its own training rows is a tautology, and the first live build
    #: duly came back perfectly calibrated to three decimals. Costs about
    #: one logistic fit per month per lead, nightly, in the child process.
    out_of_fold: bool = True


class QualityReportConfig(BaseModel):
    """The nightly ``quality.json`` build (Phase F, F4).

    Turns the corpora, the warning replay and the live scoreboard into the
    document the website's /quality page renders, and writes it to
    ``<storage.data_dir>/nowcast/quality.json`` — the directory the
    ``/nowcast/*`` routes serve from.

    Off by default and **private-instance only**, for the same reason as
    ``station_eval``: the inputs live on the corpus volume, which the
    public stack does not have. The public instance gets the finished
    document by pulling it over the shared docker network (see
    :class:`SyncConfig`), never by building it.

    Every input path is optional. A missing one nulls its section of the
    report rather than faking it, so this can be turned on before the
    whole corpus exists.
    """

    enabled: bool = False
    #: UTC wall-clock time of the daily build. Well after the monthly
    #: calibration and any overnight replay, and nowhere near the busy
    #: minute of a radar cycle.
    at_utc: str = "03:30"
    #: Minutes between LIVE refreshes of the same document, and ``0`` to
    #: turn them off.
    #:
    #: The page's scoreboard, station map, recent warnings and "is it
    #: raining now?" check all come from decision rows and a gauge store
    #: that move every 10 minutes; the reliability diagrams behind them
    #: take minutes to fit and change once a day. A live refresh rebuilds
    #: only the first half and carries the second over from the document
    #: already on disk, so it is cheap enough to run hourly. The nightly
    #: full build is unaffected and remains the only thing that refits.
    live_refresh_min: int = 60
    #: How long the child process gets before it is killed. The build is
    #: minutes over a season of rows and the fit adds more, so the default
    #: is generous; what it really bounds is a job wedged on a corrupt
    #: parquet or a filesystem that stopped answering. A timeout costs one
    #: log line and yesterday's report.
    timeout_s: Annotated[float, Field(gt=0, le=86400)] = 1800.0
    radar_corpus: Path | None = None
    station_corpus: Path | None = None
    replay_dir: Path | None = None
    persistence_json: Path | None = None
    #: The served national curves. ``None`` falls back to
    #: ``calibration.national_curves_path``, which is what the running
    #: service reads — reliability must be of the probability the site
    #: actually published, not of the raw ensemble fraction.
    national_curves: Path | None = None
    live_days: Annotated[int, Field(ge=1, le=3650)] = 90
    live_days_secondary: Annotated[int, Field(ge=1, le=3650)] = 30
    #: Also write a markdown twin here, stamped ``YYYY-MM-DD.md``.
    markdown_dir: Path | None = None
    #: Refit the push thresholds before building the report (Phase G, G4),
    #: so ``quality.json``'s ``thresholds`` section describes the table the
    #: service is serving as of tonight rather than last night's.
    fit_thresholds: FitThresholdsConfig = Field(
        default_factory=FitThresholdsConfig,
    )
    #: Refit the gauge-trained post-processing model (Phase H, H-P) BEFORE
    #: the threshold fit, so tonight's thresholds are fitted on tonight's
    #: probability. Full nightly build only — never on the hourly live
    #: refresh, which exists to move the live sections and nothing else.
    fit_postprocess: FitPostprocessConfig = Field(
        default_factory=FitPostprocessConfig,
    )
    #: Score the page's gauge reliability curve on the SERVED probability,
    #: off the decision rows, instead of on the station corpus's curve
    #: (Phase H). Full nightly build only; the hourly refresh carries the
    #: result over with the rest of the reliability section.
    gauge_reliability: GaugeReliabilityConfig = Field(
        default_factory=GaugeReliabilityConfig,
    )
    #: RE-DECIDE the page's warning scoreboard under the rule the push
    #: service actually runs, instead of counting the ``notify`` rows the
    #: decision trees stored.
    #:
    #: The trees were generated with a fixed subscriber row (40 % at
    #: 30 min); the service decides with the nightly fitted threshold
    #: table on the post-processed probability. Scoring the stored actions
    #: therefore measures a rule nobody is subscribed to. With this on,
    #: the builder replays ``push.engine.evaluate`` over the rows' own
    #: probabilities at the served threshold — nothing on disk is
    #: rewritten, and the answer follows every refit. Both the nightly
    #: build and the hourly live refresh do it.
    #:
    #: Off falls back to the stored actions, and ``methods`` says the
    #: scoreboard is scored "as recorded" rather than "re-decided".
    score_served_rule: bool = True

    @field_validator("at_utc")
    @classmethod
    def _at_utc_valid(cls, v: str) -> str:
        if not _UTC_HHMM_RE.match(v):
            raise ValueError(
                "quality_report at_utc must be a 24-hour 'HH:MM' UTC string",
            )
        return v

    @field_validator("live_refresh_min")
    @classmethod
    def _live_refresh_valid(cls, v: int) -> int:
        """0 (off) or 5–720 minutes.

        The floor is not arbitrary: a live refresh still re-reads a
        season of decision rows and the gauge store in a child process,
        which is seconds of CPU beside a live service on a 12 GB VM.
        Anything under five minutes would also outrun its own inputs —
        the decision rows it reads are written once per radar cycle. The
        ceiling is half a day, past which the nightly build is the
        cheaper answer.
        """
        if v == 0 or 5 <= v <= 720:
            return v
        raise ValueError(
            "quality_report live_refresh_min must be 0 (off) or between "
            "5 and 720 minutes",
        )


class SyncConfig(BaseModel):
    """Pull published artifacts from the private instance (Phase F, F4).

    The public instance computes its own nowcast but can compute neither
    the quality report nor the calibration curves — both need the corpus,
    which only the private instance has. This task copies the finished
    files across the shared docker network: one conditional HTTP GET per
    file per ``interval_min``, written atomically into place.

    **Last good wins.** A failed fetch — connection refused, 500, a body
    that is not the JSON it claims to be — leaves whatever is already on
    disk untouched. A public instance whose private peer is down keeps
    serving yesterday's report, which is the honest degradation: the
    document carries its own ``generated_at_utc`` and the page shows it.

    ``files`` are paths relative to ``source_url``. They land under
    ``storage.data_dir`` by the same relative path, with one deliberate
    exception: ``calibration/national_curves.json`` goes to
    ``calibration.national_curves_path``, because that is where the
    running engine reads its curves from.
    """

    enabled: bool = False
    #: Base URL of the private sidecar, e.g.
    #: ``http://dmi-nowcast-sidecar:8081``. Required when enabled.
    source_url: str | None = None
    interval_min: Annotated[int, Field(ge=1, le=1440)] = 60
    files: list[str] = Field(
        default_factory=lambda: [
            "nowcast/quality.json",
            "calibration/national_curves.json",
            # The gauge-trained post-processing model (Phase H, H-P). The
            # public instance runs its own push engine but has no gauge
            # store, so it can only ever receive this file. Without it the
            # notifications there fall back to the curve — a working
            # service with the worse probability.
            "calibration/postprocess.json",
        ],
    )
    timeout_s: Annotated[float, Field(gt=0, le=300)] = 30.0
    #: Refuse a body larger than this. The quality report is well under a
    #: megabyte with a hundred stations; 16 MB is orders of headroom and
    #: still bounds what a misconfigured source can push into the volume.
    max_bytes: Annotated[int, Field(ge=1024, le=256 * 1024 * 1024)] = 16 * 1024 * 1024
    #: Optional bearer for the source. The private instance normally has
    #: no key on the shared docker network, hence ``None``.
    api_key: str | None = None

    @field_validator("files")
    @classmethod
    def _files_are_safe_relative_paths(cls, v: list[str]) -> list[str]:
        out = [f.strip().lstrip("/") for f in v]
        if not out or any(not f for f in out):
            raise ValueError("sync files must be non-empty relative paths")
        if len(set(out)) != len(out):
            raise ValueError("sync files must be unique")
        for name in out:
            parts = PurePosixPath(name).parts
            if not parts or any(p in ("..", ".") for p in parts):
                raise ValueError(
                    f"sync file {name!r} must be a relative path without '..'",
                )
        return out

    @model_validator(mode="after")
    def _needs_a_source(self) -> "SyncConfig":
        if self.enabled and not self.source_url:
            raise ValueError("sync.enabled requires sync.source_url")
        if self.source_url and not self.source_url.startswith(("http://", "https://")):
            raise ValueError("sync.source_url must be an http:// or https:// URL")
        return self


class Config(BaseSettings):
    """Sidecar config root. Env-var overrides via ``DMI_NOWCAST_*``."""

    model_config = SettingsConfigDict(
        env_prefix="DMI_NOWCAST_",
        env_nested_delimiter="__",
        env_file=None,  # Sidecar uses YAML, not .env (devs use config.yaml).
        extra="forbid",
    )

    home: HomeConfig
    poll: PollConfig = Field(default_factory=PollConfig)
    dmi: DmiConfig = Field(default_factory=DmiConfig)
    forecast: ForecastConfig = Field(default_factory=ForecastConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    lightning: LightningConfig = Field(default_factory=LightningConfig)
    push: PushConfig = Field(default_factory=PushConfig)
    station_obs: StationObsConfig = Field(default_factory=StationObsConfig)
    postprocess: PostprocessConfig = Field(default_factory=PostprocessConfig)
    station_eval: StationEvalConfig = Field(default_factory=StationEvalConfig)
    quality_report: QualityReportConfig = Field(default_factory=QualityReportConfig)
    sync: SyncConfig = Field(default_factory=SyncConfig)

    @model_validator(mode="after")
    def _station_obs_not_public(self) -> "Config":
        """The poller must have somewhere bounded, or private, to write.

        Until S5 this was a flat refusal: the public instance owns no
        corpus volume, so a gauge poller there would spend DMI's fair-use
        budget writing to a container filesystem nobody reads. What
        changed is the second half of that sentence — the public
        instance's own cycle now reads neighbour gauges out of a store on
        its data volume, every frame, at a ten-minute visibility horizon.
        So it may poll on exactly one condition: ``store_dir`` names that
        bounded store, which is the difference between a working set the
        service reads back and an unbounded archive nobody does.

        ``store_dir`` may not BE the corpus, either. The bounded store is
        pruned to ``retention_days`` and the corpus archive is the
        benchmark's ground truth; the one thing that must never happen on
        this path is retention deleting months of it.

        Config load is the only place any of this can be caught before the
        first request goes out.
        """
        if not self.station_obs.enabled:
            return self
        store_dir = self.station_obs.store_dir
        if store_dir is None and self.server.public_mode:
            raise ValueError(
                "station_obs.enabled is not allowed with server.public_mode: "
                "gauge polling belongs to the LAN instance that owns the "
                "corpus — unless station_obs.store_dir names a bounded store "
                "on the data volume, which is how a public instance feeds its "
                "own ng_* features",
            )
        if store_dir is None and self.storage.corpus_dir is None:
            raise ValueError(
                "station_obs.enabled requires storage.corpus_dir — the gauge "
                "archive is written under <corpus_dir>/stations/",
            )
        if (
            store_dir is not None
            and self.storage.corpus_dir is not None
            and Path(store_dir) == Path(self.storage.corpus_dir)
        ):
            raise ValueError(
                "station_obs.store_dir must not be storage.corpus_dir: the "
                "bounded store is pruned to station_obs.retention_days and "
                "the corpus archive is the benchmark's ground truth. Leave "
                "store_dir null to write the corpus, unpruned",
            )
        return self

    @model_validator(mode="after")
    def _push_lead_options_are_served(self) -> "Config":
        """Every offered horizon must be a lead the national grids carry.

        ``push.lead_options`` is what the subscribe form shows and what
        ``POST /api/push/subscribe`` accepts. A lead outside
        ``forecast.national.leads_min`` would sample ``None`` for ever:
        the subscription would be stored, evaluated on every cycle, and
        could never warn. ``None`` derives the list instead and cannot be
        wrong by construction.
        """
        offered = self.push.lead_options
        if offered is None:
            return self
        served = list(self.forecast.national.leads_min)
        missing = [lead for lead in offered if lead not in served]
        if missing:
            raise ValueError(
                "push lead_options "
                f"{missing} are not in forecast.national.leads_min {served}",
            )
        return self

    @model_validator(mode="after")
    def _station_eval_is_private(self) -> "Config":
        """Refuse the gauge scoreboard on anything but the private instance.

        Same guard as the gauge poller above, for the same reason — the
        public instance is internet-facing and owns no corpus volume, and
        ``server.public_mode`` is how this codebase says so. Two more
        fatal-at-load checks ride along: without a corpus dir the rows and
        the state file have nowhere to go, and a rule lead the national
        products never publish would sample ``None`` for ever, quietly
        recording stations that can never warn.
        """
        if not self.station_eval.enabled:
            return self
        if self.server.public_mode:
            raise ValueError(
                "station_eval.enabled is not allowed with server.public_mode: "
                "the gauge scoreboard belongs to the LAN instance that owns "
                "the corpus",
            )
        if self.storage.corpus_dir is None:
            raise ValueError(
                "station_eval.enabled requires storage.corpus_dir — the eval "
                "rows and state are written under <corpus_dir>/stations/",
            )
        if self.station_eval.rules.lead_min not in self.forecast.national.leads_min:
            raise ValueError(
                "station_eval.rules.lead_min must be one of "
                f"forecast.national.leads_min {self.forecast.national.leads_min}",
            )
        return self

    @model_validator(mode="after")
    def _quality_report_is_private(self) -> "Config":
        """The report is BUILT on the private instance and only there.

        Same reasoning as ``station_eval`` above: the corpora, the gauge
        store and the replay output all live on the corpus volume, which
        the public stack does not mount. The public instance receives the
        finished document over ``sync`` instead — refusing here is what
        keeps someone from "fixing" a blank /quality page by turning the
        builder on in the wrong config.
        """
        if not self.quality_report.enabled:
            return self
        if self.server.public_mode:
            raise ValueError(
                "quality_report.enabled is not allowed with server.public_mode: "
                "the report is built on the LAN instance that owns the corpus "
                "and pulled by the public one via sync.enabled",
            )
        if self.storage.corpus_dir is None:
            raise ValueError(
                "quality_report.enabled requires storage.corpus_dir — the gauge "
                "store, the live scoreboard rows and the station points all "
                "live under <corpus_dir>/stations/",
            )
        return self

    @classmethod
    def settings_customise_sources(  # noqa: PLR0913
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        """Make env vars beat YAML (init_settings).

        Default pydantic-settings precedence is init > env, which means
        a value present in config.yaml can't be overridden via the
        ``DMI_NOWCAST_*`` env vars. For docker-compose-style deployments
        we want the opposite: YAML is the baseline, env vars override.
        """
        return env_settings, init_settings, dotenv_settings, file_secret_settings


DEFAULT_CONFIG_PATH = Path("config.yaml")


def load_config(path: Path | None = None) -> Config:
    """Read YAML + env overrides into a validated ``Config``.

    ``path`` overrides the env-var lookup. Missing file raises
    ``FileNotFoundError`` — sidecar refuses to start without an explicit
    config because every field below has a domain meaning and silent
    defaults would mask deployment mistakes (e.g. nowcasting for the
    wrong location).
    """
    if path is None:
        path = Path(os.environ.get("DMI_NOWCAST_CONFIG", str(DEFAULT_CONFIG_PATH)))
    if not path.is_file():
        raise FileNotFoundError(
            f"sidecar config not found at {path}; copy "
            f"sidecar/config.example.yaml to {path} or set DMI_NOWCAST_CONFIG"
        )
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top-level must be a mapping, got {type(raw).__name__}")
    # pydantic-settings env-var overrides happen automatically inside
    # ``Config(**raw)`` since BaseSettings merges env vars over kwargs.
    return Config(**raw)
