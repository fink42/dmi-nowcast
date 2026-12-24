"""The ``/api/push/*`` HTTP surface.

Five routes, in two groups:

**Public** (allow-listed in ``app.py``'s public-mode gate, reachable by an
anonymous browser):

- ``GET  /api/push/config``      — is push on, the VAPID public key, and
  the option lists the UI renders. ``{"enabled": false}`` when off.
- ``GET  /api/push/options``     — the one knob (Phase G): the horizons on
  offer and, for each, the percent it warns at and whether that came from
  the fitted table or the fallback. Cacheable for five minutes; it changes
  once a night at most.
- ``POST /api/push/subscribe``   — store or update one browser
  subscription plus its alert preferences.
- ``POST /api/push/unsubscribe`` — forget one endpoint. Idempotent.

**Private** (bearer-gated *and* deliberately absent from the public
allow-list, so in public mode they 404 without the key):

- ``POST /api/push/test``  — send the canned test notification.
- ``GET  /api/push/stats`` — counts and the last fan-out summary.

Every route answers ``503`` while push is disabled (or failed to
initialise), never ``404`` — the routes exist, the feature does not.

Validation is layered: ``push.limits`` answers an oversize body (413) or
a client over its rate (429) before anything is parsed; pydantic handles
shapes and bounds (422); the handler handles anything that depends on
configuration, on the radar grid or on the key material (400 with a
readable ``detail``) — ``p256dh`` must decode to an uncompressed point on
P-256 and ``auth`` to 16 bytes, as every browser sends them. Nothing is
written unless every check passed.

**The routes never reload the engine's tables.** The two
post-processing tables they are handed are the ones the cycle scores
with, and the cycle is their only reloader: a request that re-parsed a
7 MB model on a worker thread while the cycle scored with it would be two
writers racing one swap. A router built WITHOUT them (a test, a script)
owns its own and loads each once. The threshold table is different — a
small JSON document swapped in one assignment, which the routes may
re-stat as they always did, so a refit is visible without a cycle.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
from typing import TYPE_CHECKING, Annotated, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from cryptography.hazmat.primitives.asymmetric import ec
from pydantic import BaseModel, ConfigDict, Field, model_serializer

from dmi_nowcast_core.postprocess import TARGET_ONSET
from dmi_nowcast_core.push_thresholds import LoadedModels

from ..config import Config
from ..national_sample import sample_point
from .endpoint_policy import validate_endpoint
from .paths import (
    resolved_onset_model_path,
    resolved_postprocess_path,
    resolved_thresholds_path,
)
from .postprocess import PostprocessTable
from .store import NewSubscription, PushStore, sub_id
from .thresholds import ThresholdTable, models_of

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .service import PushService

_log = structlog.get_logger(__name__)

_NO_STORE = {"Cache-Control": "no-store"}
# The fitted table is rewritten once a night at most and every field in the
# options answer is derived from it, so five minutes of shared caching costs
# nothing and takes the whole surface off the request path for a busy page.
_CACHE_5_MIN = {"Cache-Control": "public, max-age=300"}
_HHMM = r"^(?:[01]\d|2[0-3]):[0-5]\d$"
# Endpoint and key bounds. A browser endpoint is a URL well under 1 KB and
# the two keys are fixed-size base64; the caps exist so a hostile body
# cannot fill the SQLite file.
_MAX_ENDPOINT = 2048
_MAX_KEY = 512


_B64URL = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
)


def _b64url_decode(value: str) -> bytes | None:
    """Strict base64url (trailing padding optional) → bytes, or None."""
    text = value.rstrip("=")
    if not text or any(ch not in _B64URL for ch in text):
        return None
    try:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (binascii.Error, ValueError):
        return None


def key_problem(p256dh: str, auth: str) -> str | None:
    """Why these subscription keys cannot be used, or None.

    ``p256dh`` is the browser's ECDH public key: 65 bytes, uncompressed
    (``0x04``), and a real point on P-256 — anything else would fail at
    encryption time on every send. ``auth`` is the 16-byte auth secret.
    """
    raw = _b64url_decode(p256dh)
    if raw is None or len(raw) != 65 or raw[0] != 0x04:
        return "keys.p256dh must be a base64url uncompressed P-256 point"
    try:
        ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), raw)
    except ValueError:
        return "keys.p256dh is not a point on P-256"
    secret = _b64url_decode(auth)
    if secret is None or len(secret) != 16:
        return "keys.auth must be 16 bytes, base64url"
    return None


def _require_api_key(request: Request) -> None:
    """Bearer dependency for the private routes.

    Imported lazily: ``app`` imports this module to register the router, so
    a module-level import of ``app.require_api_key`` would be circular.
    """
    from ..app import require_api_key

    require_api_key(request)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class PushKeys(BaseModel):
    """The two keys a ``PushSubscription`` carries (ECDH + auth secret)."""

    p256dh: Annotated[str, Field(min_length=1, max_length=_MAX_KEY)]
    auth: Annotated[str, Field(min_length=1, max_length=_MAX_KEY)]


class BrowserSubscription(BaseModel):
    """``PushSubscription.toJSON()`` as the browser produces it.

    ``expirationTime`` is accepted (browsers send it, usually ``null``) and
    ignored — the store keeps only what a send needs.
    """

    model_config = ConfigDict(extra="ignore")

    endpoint: Annotated[str, Field(min_length=1, max_length=_MAX_ENDPOINT)]
    keys: PushKeys
    expirationTime: Any | None = None  # noqa: N815 - the browser's field name


class QuietHoursIn(BaseModel):
    enabled: bool
    start: Annotated[str, Field(pattern=_HHMM)] = "22:00"
    end: Annotated[str, Field(pattern=_HHMM)] = "07:00"


class SubscribeRequest(BaseModel):
    subscription: BrowserSubscription
    lat: Annotated[float, Field(ge=-90.0, le=90.0)]
    lon: Annotated[float, Field(ge=-180.0, le=180.0)]
    # The hidden override. Absent or null — the normal case — means "use
    # the fitted threshold for ``lead_min``", which is the whole point of
    # Phase G: the subscriber chooses a horizon and nothing else.
    threshold_pct: Annotated[int | None, Field(ge=1, le=99)] = None
    lead_min: Annotated[int, Field(ge=1, le=180)]
    quiet_hours: QuietHoursIn | None = None
    # IANA zone name; the length cap keeps a junk value out of the DB
    # before ``ZoneInfo`` even sees it.
    tz: Annotated[str, Field(min_length=1, max_length=64)]
    lang: Literal["da", "en"]


class UnsubscribeRequest(BaseModel):
    endpoint: Annotated[str, Field(min_length=1, max_length=_MAX_ENDPOINT)]


class TestRequest(BaseModel):
    endpoint: Annotated[str | None, Field(max_length=_MAX_ENDPOINT)] = None


class QuietHoursOut(BaseModel):
    enabled: bool
    start: str
    end: str


class PushDefaults(BaseModel):
    threshold_pct: int
    lead_min: int
    quiet_hours: QuietHoursOut


class PushConfigResponse(BaseModel):
    """``{"enabled": false}`` when off; the full shape when on.

    Served with ``response_model_exclude_none=True`` so the disabled answer
    really is that one key — a frontend switches on it.
    """

    enabled: bool
    vapid_public_key: str | None = None
    threshold_options_pct: list[int] | None = None
    lead_options_min: list[int] | None = None
    defaults: PushDefaults | None = None
    capacity_reached: bool | None = None


class SubscribeResponse(BaseModel):
    """What was stored, and the rule it will actually be evaluated under.

    ``effective_threshold_pct`` is what the next fan-out will compare this
    subscription's probability against, and ``threshold_source`` says who
    decided it: ``"override"`` (the request carried a percent),
    ``"table"`` (the fitted file) or ``"fallback"`` (a lead the fit cannot
    speak for). ``fitted_at_utc`` is the table's stamp, null when there is
    no usable table.
    """

    ok: bool
    created: bool
    effective_threshold_pct: int
    threshold_source: str
    fitted_at_utc: str | None = None


class UnsubscribeResponse(BaseModel):
    ok: bool
    deleted: bool


class ThresholdOut(BaseModel):
    threshold_pct: int
    source: str
    # S11, additive: set only for a lead on the onset AND rule, where
    # ``threshold_pct`` is the onset threshold (the headline) and
    # ``post_threshold_pct`` the p_post half (0 = onset alone decides).
    onset_threshold_pct: int | None = None
    post_threshold_pct: int | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_onset(self, handler: Any) -> dict:
        # Absent on a single-threshold lead, so its row reads exactly as
        # it did before S11.
        data = handler(self)
        for key in ("onset_threshold_pct", "post_threshold_pct"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class PushOptionsResponse(BaseModel):
    """The one knob, resolved: horizons on offer and the rule behind each.

    ``probability_source`` and ``postprocess_fitted_at_utc`` are additive
    (Phase H): which probability this instance's notifications are decided
    on, and the stamp of the model behind it. A deployed client that does
    not know the fields sees the answer it always did.
    """

    lead_options: list[int]
    fallback_threshold_pct: int
    fitted_at_utc: str | None = None
    thresholds: dict[str, ThresholdOut]
    probability_source: str = "curve"
    postprocess_fitted_at_utc: str | None = None


class SendResponse(BaseModel):
    sent: int
    failed: int
    removed: int


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

def lead_options(config: Config) -> list[int]:
    """The horizons the subscribe form offers and ``/subscribe`` accepts.

    ``push.lead_options`` when set — validated on the whole ``Config`` to
    be a subset of ``forecast.national.leads_min``, so a configured
    horizon is always one the grids carry. Unset, they are derived exactly
    as they were before the setting existed: every national probability
    lead at or after ``push.min_lead_min``. Either way a lead that could be
    selected and then never evaluated cannot get through.
    """
    configured = config.push.lead_options
    if configured:
        return sorted(int(lead) for lead in configured)
    return sorted(
        int(lead)
        for lead in config.forecast.national.leads_min
        if int(lead) >= config.push.min_lead_min
    )


def build_router(
    config: Config,
    *,
    store: PushStore | None = None,
    public_key: str | None = None,
    service: "PushService | None" = None,
    thresholds: ThresholdTable | None = None,
    postprocess: "PostprocessTable | None" = None,
    onset_postprocess: "PostprocessTable | None" = None,
) -> APIRouter:
    """Build the ``/api/push`` router.

    ``store``/``public_key``/``service`` are ``None`` when push is disabled
    **or** when its initialisation failed; either way the routes answer as
    "disabled" rather than pretending to work.
    """
    router = APIRouter(prefix="/api/push", tags=["push"])
    enabled = bool(config.push.enabled and store is not None and public_key)
    # The same table the service evaluates against, so what /subscribe
    # promises and what the fan-out does can never drift apart. A router
    # built without one still answers — with the fallback for every lead.
    table = thresholds if thresholds is not None else ThresholdTable(
        resolved_thresholds_path(config),
        models=lambda: (
            models_of(post_table, onset_table)
            if config.push.probability_source == "postprocess"
            else LoadedModels()
        ),
    )
    #: Model tables this router constructed itself — the only ones it loads.
    own_tables: list[Any] = []
    # The engine's own post-processing table (Phase H), so what /options
    # reports is the model the fan-out actually scored with. A router
    # built without one reports the file on disk; one built with neither
    # reports "no model", which is the honest answer for an instance that
    # has never been fitted.
    post_table = postprocess if postprocess is not None else PostprocessTable(
        resolved_postprocess_path(config),
    )
    if postprocess is None:
        own_tables.append(post_table)
    # S11: the push-only onset model, for the same reason — whether the
    # onset AND rule can actually be applied decides what /options shows.
    onset_table = (
        onset_postprocess if onset_postprocess is not None
        else PostprocessTable(
            resolved_onset_model_path(config), target=TARGET_ONSET,
        )
    )
    if onset_postprocess is None:
        own_tables.append(onset_table)

    async def _load_own_tables() -> None:
        """Load (once) the tables nobody else loads. Never a shared one."""
        for own in own_tables:
            if not own.loaded:
                await asyncio.to_thread(own.maybe_reload)

    def _onset_active() -> bool:
        return (
            config.push.probability_source == "postprocess"
            and post_table.active
            and onset_table.active
        )

    def _require_enabled() -> PushStore:
        if not enabled or store is None:
            raise HTTPException(
                status_code=503, detail="push notifications are disabled",
            )
        return store

    @router.get(
        "/config",
        response_model=PushConfigResponse,
        response_model_exclude_none=True,
    )
    async def push_config(response: Response) -> PushConfigResponse:
        """What the browser needs to render the subscribe form.

        ``threshold_options_pct`` and ``defaults.threshold_pct`` are the
        bounds and default of the hidden OVERRIDE since Phase G, not a
        menu: the percent a horizon warns at is at ``/options``, resolved
        from the fitted table. They stay in the response because removing
        a field breaks deployed clients, and because an operator building
        a subscription by hand still needs the allowed range.
        """
        response.headers.update(_NO_STORE)
        if not enabled or store is None:
            return PushConfigResponse(enabled=False)
        count = await asyncio.to_thread(store.count)
        pc = config.push
        return PushConfigResponse(
            enabled=True,
            vapid_public_key=public_key,
            threshold_options_pct=list(pc.threshold_options_pct),
            lead_options_min=lead_options(config),
            defaults=PushDefaults(
                threshold_pct=pc.default_threshold_pct,
                lead_min=pc.default_lead_min,
                quiet_hours=QuietHoursOut(
                    enabled=False,
                    start=pc.default_quiet_start,
                    end=pc.default_quiet_end,
                ),
            ),
            capacity_reached=count >= pc.max_subscriptions,
        )

    @router.get("/options", response_model=PushOptionsResponse)
    async def push_options(response: Response) -> PushOptionsResponse:
        """The horizons on offer and the percent each one warns at.

        The subscriber's only choice is the horizon; this says what
        choosing it means. ``source`` per lead is ``"table"`` when the
        nightly fit produced a pick for it and ``"fallback"`` when it did
        not — a horizon nobody could fit yet behaves exactly as the site
        behaved before the fit existed, and says so rather than pretending
        the number was measured.

        Publicly cacheable for five minutes: the table changes once a
        night at most, and the answer carries its own ``fitted_at_utc`` so
        a stale copy is legible rather than misleading.
        """
        _require_enabled()
        response.headers.update(_CACHE_5_MIN)
        leads = lead_options(config)
        await asyncio.to_thread(table.maybe_reload)
        await _load_own_tables()
        active = (
            config.push.probability_source == "postprocess" and post_table.active
        )
        return PushOptionsResponse(
            lead_options=leads,
            fallback_threshold_pct=table.fallback_threshold_pct,
            fitted_at_utc=table.fitted_at_utc,
            thresholds={
                key: ThresholdOut(**value)
                for key, value in table.snapshot(
                    leads, onset_active=_onset_active(),
                ).items()
            },
            # What the rule reads, after the model's own availability:
            # configured for the model but without one, this says
            # "curve", because that is what a notification would be
            # decided on right now.
            probability_source=(
                "postprocess" if active else "curve"
            ),
            postprocess_fitted_at_utc=(
                post_table.fitted_at_utc if active else None
            ),
        )

    @router.post("/subscribe", response_model=SubscribeResponse)
    async def subscribe(
        body: SubscribeRequest, request: Request, response: Response,
    ) -> SubscribeResponse:
        """Store (or replace) one subscription and its preferences."""
        response.headers.update(_NO_STORE)
        active = _require_enabled()
        pc = config.push

        # ``threshold_pct`` is an OVERRIDE now, not a choice: absent (the
        # normal case) the fitted table decides from ``lead_min``. When one
        # IS sent it still has to be one of the configured options — the
        # bounds exist so a hostile or careless body cannot install a 1 %
        # rule that pushes on every frame.
        if (
            body.threshold_pct is not None
            and body.threshold_pct not in pc.threshold_options_pct
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "threshold_pct must be one of "
                    f"{list(pc.threshold_options_pct)}"
                ),
            )
        leads = lead_options(config)
        if body.lead_min not in leads:
            raise HTTPException(
                status_code=400, detail=f"lead_min must be one of {leads}",
            )
        try:
            ZoneInfo(body.tz)
        except (ZoneInfoNotFoundError, ValueError):
            raise HTTPException(
                status_code=400, detail="tz must be an IANA time-zone name",
            ) from None

        reason = validate_endpoint(
            body.subscription.endpoint, pc.allowed_endpoint_host_suffixes,
        ) or key_problem(
            body.subscription.keys.p256dh, body.subscription.keys.auth,
        )
        if reason is not None:
            raise HTTPException(status_code=400, detail=reason)

        # Off-coverage check, using the same sampler /forecast uses, so a
        # point that can never produce a notification is refused at
        # subscribe time rather than silently never firing. Before the
        # first national cycle there is nothing to check against: accept.
        engine = getattr(request.app.state, "engine", None)
        latest = getattr(engine, "national_latest", None) if engine else None
        geo = getattr(engine, "geo", None) if engine else None
        if latest is not None and geo is not None:
            products, _radar_ts = latest
            if sample_point(products, geo, body.lat, body.lon) is None:
                raise HTTPException(
                    status_code=400,
                    detail="coordinates outside the radar composite grid",
                )

        endpoint = body.subscription.endpoint
        existing = await asyncio.to_thread(active.get, endpoint)
        if existing is None:
            count = await asyncio.to_thread(active.count)
            if count >= pc.max_subscriptions:
                raise HTTPException(
                    status_code=503,
                    detail="subscription capacity reached; try again later",
                )

        quiet = body.quiet_hours
        created = await asyncio.to_thread(
            active.upsert,
            NewSubscription(
                endpoint=endpoint,
                p256dh=body.subscription.keys.p256dh,
                auth=body.subscription.keys.auth,
                lat=body.lat,
                lon=body.lon,
                threshold_pct=body.threshold_pct,
                lead_min=body.lead_min,
                quiet_enabled=bool(quiet.enabled) if quiet else False,
                quiet_start=quiet.start if quiet else pc.default_quiet_start,
                quiet_end=quiet.end if quiet else pc.default_quiet_end,
                tz=body.tz,
                lang=body.lang,
            ),
        )
        if body.threshold_pct is not None:
            effective, source = int(body.threshold_pct), "override"
        else:
            await asyncio.to_thread(table.maybe_reload)
            await _load_own_tables()
            # What the subscriber is shown; on the onset AND rule the
            # onset threshold (see ``ThresholdTable.headline``).
            effective, source, _onset = table.headline(
                body.lead_min, onset_active=_onset_active(),
            )
        _log.info(
            "push_subscribed",
            sub=sub_id(endpoint),
            created=created,
            lead_min=body.lead_min,
            threshold_pct=effective,
            threshold_source=source,
            lang=body.lang,
        )
        return SubscribeResponse(
            ok=True,
            created=created,
            effective_threshold_pct=effective,
            threshold_source=source,
            fitted_at_utc=table.fitted_at_utc,
        )

    @router.post("/unsubscribe", response_model=UnsubscribeResponse)
    async def unsubscribe(
        body: UnsubscribeRequest, response: Response,
    ) -> UnsubscribeResponse:
        """Forget one endpoint. 200 whether or not it was there — a browser
        unsubscribing twice is not an error, and the difference would leak
        whether an endpoint is registered."""
        response.headers.update(_NO_STORE)
        active = _require_enabled()
        deleted = await asyncio.to_thread(active.delete, body.endpoint)
        _log.info("push_unsubscribed", sub=sub_id(body.endpoint), deleted=deleted)
        return UnsubscribeResponse(ok=True, deleted=deleted)

    @router.post(
        "/test",
        response_model=SendResponse,
        dependencies=[Depends(_require_api_key)],
    )
    async def send_test(
        response: Response, body: TestRequest | None = None,
    ) -> SendResponse:
        """Send the canned test payload to one endpoint, or to all of them."""
        response.headers.update(_NO_STORE)
        _require_enabled()
        if service is None:
            raise HTTPException(
                status_code=503, detail="push notifications are disabled",
            )
        counts = await service.send_test(body.endpoint if body else None)
        return SendResponse(**counts)

    @router.get(
        "/stats",
        response_model=None,
        dependencies=[Depends(_require_api_key)],
    )
    async def stats(response: Response) -> dict:
        """Operator view: how many subscriptions, and what the last cycle did.

        Counts only — no endpoints, no coordinates.
        """
        response.headers.update(_NO_STORE)
        active = _require_enabled()
        base = await asyncio.to_thread(active.stats)
        last_ts = getattr(service, "last_evaluated_radar_ts", None)
        return {
            **base,
            "last_evaluated_radar_ts": last_ts.isoformat() if last_ts else None,
            "last_fanout": getattr(service, "last_fanout", None),
        }

    return router


__all__ = [
    "BrowserSubscription",
    "PushConfigResponse",
    "PushOptionsResponse",
    "SubscribeRequest",
    "build_router",
    "key_problem",
    "lead_options",
]
