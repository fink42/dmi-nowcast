"""The fitted post-processing model, as the running service reads it (H-P).

The served ``p_rain[L]`` is a per-lead isotonic map of the STEPS ensemble
fraction and nothing else, and with 16 members sharing one motion field
that fraction saturates: a 13 mm/h band 13 km upstream and a drizzle edge
that will die before it arrives both read "1.0 raw" and both come out at
the same calibrated ≈ 0.55. A model on the features the cycle already has
— the raw fraction at every lead, how much rain sits upstream along the
flow and how far away, how fast it moves, the season, the hour, the frame
age, the distance to a radar — separates them: leave-one-month-out at the
gauges it beat the curve by ΔBSS +0.14…+0.19 at every lead and every
season, and the shipped warning rule by ΔF1 +0.03…+0.06 at three of four
leads (``archive/l3_and_postprocess_20260911/``).

Two things live here.

:class:`PostprocessTable`
    The read side of ``postprocess.json``, following
    :class:`~dmi_nowcast_sidecar.push.thresholds.ThresholdTable` exactly —
    the file is replaced under a running process (by the nightly refit on
    the private instance, by the ``sync`` task on the public one), so a
    ``(mtime_ns, size)`` stamp is compared before each use and the
    document re-read only when it moved; a writer calls
    :meth:`~PostprocessTable.note_changed` so a same-second rewrite is
    still picked up; and every failure mode — missing file, unreadable
    file, a schema version this build does not know, JSON that is not a
    model — degrades to **inactive** plus one log line. Inactive means the
    engine decides on the curve-calibrated number, which is what it did
    before this existed.

:class:`CyclePostprocess`
    One cycle's answer for the points it serves: the feature row and the
    post-processed probability per lead, computed ONCE for the union of
    every subscription's point, the gauge-eval stations and home, and
    published beside the national products so the push fan-out and the
    scoreboard read the same numbers off the same frame.

The features themselves come from ``dmi_nowcast_core.postprocess`` — the
same extraction and the same row assembler the offline replay uses, so a
model fitted on replay rows is applied to live rows of identical shape.
``sidecar/tests/test_push_postprocess.py`` pins that parity.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import structlog

from dmi_nowcast_core import postprocess as core_postprocess
from dmi_nowcast_core.arrival import point_arrival_min
from dmi_nowcast_core.postprocess import PostprocessModel
from dmi_nowcast_core.warning_score import MODEL_ONSET_COLUMN, MODEL_WET_COLUMN

_log = structlog.get_logger(__name__)

#: Where a probability the engine used came from. ``"postprocess"`` is the
#: fitted model, ``"curve"`` the served isotonic calibration — the
#: fallback whenever the model has nothing to say about a point.
ProbabilitySource = str

#: Coordinates are rounded to this many decimals before they are used as a
#: key. ~1e-6 deg is about 0.1 m: far finer than the 500 m composite pixel,
#: so two rows that round together really are the same pixel, and far
#: coarser than float noise, so a subscription's stored coordinate and the
#: same coordinate read back from SQLite cannot miss each other.
_KEY_DECIMALS = 6


def point_key(lat: float, lon: float) -> tuple[float, float]:
    """The identity of a served point: its rounded coordinate, nothing else.

    Deliberately NOT the subscription's endpoint or the station's id. The
    cycle computes features for a set of *places*; it has no business
    knowing whose they are, and an endpoint is a bearer capability that
    must not travel outside the push store (see ``push.service``).
    """
    return (round(float(lat), _KEY_DECIMALS), round(float(lon), _KEY_DECIMALS))


def _file_stamp(path: Path) -> tuple[int, int] | None:
    """``(mtime_ns, size)``, or None when the file is not there.

    Both halves, exactly as ``compute._file_stamp`` and
    ``push.thresholds._file_stamp``: a same-second rewrite on a filesystem
    with coarse timestamps would otherwise look unchanged.
    """
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def _lead_width(lead_model: Any) -> int | None:
    """How many design columns this lead expects, or None when it cannot say.

    A tree ensemble records the width it was fitted on (``n_features``),
    except that a document written before that field existed stores 0,
    which means "unknown" and not "zero columns". A logistic's width is
    the length of its coefficient vector — and a hand-built tree document
    carries an empty one, which is why the ensemble is asked first.
    """
    trees = getattr(lead_model, "trees", None)
    if trees is not None:
        width = int(getattr(trees, "n_features", 0) or 0)
        return width or None
    coefficients = getattr(lead_model, "coefficients", ())
    return len(coefficients) or None


def _structural_problem(model: PostprocessModel) -> str | None:
    """Why this document cannot be served, or None when it can be.

    The check that matters is WIDTH: the design is built from
    ``features.names``, and a lead model fitted on a different number of
    columns cannot consume it. Until now that mismatch surfaced as an
    exception inside every single predict, caught and turned into a
    curve-calibrated answer plus one warning line per cycle — a service
    that had silently stopped using its model and said so only in a place
    that looks like ordinary noise. Catching it once, at load, turns a
    permanent silent degradation into a single loud one.

    The protocol is checked too, and for the same reason: a value this
    build does not recognise would be served as if it were ``at-gauge``,
    which for a future masked protocol means serving a model rows it was
    never fitted on. Refusing is the safe direction. So is an unknown
    ``truth``, for the limits are paired with the model by it.

    Last, ``serving_problem``: the document's own design must rebuild the
    fitted columns, and the model must score one made-up row.
    """
    width = len(model.feature_names)
    if width == 0:
        return "the document names no design column"
    if str(model.protocol) not in core_postprocess.PROTOCOLS:
        return (
            f"protocol {model.protocol!r} is not one this build knows "
            f"({', '.join(core_postprocess.PROTOCOLS)})"
        )
    if model.truth_kind not in core_postprocess.TRUTH_KINDS:
        return (
            f"truth {model.truth_kind!r} is not one this build knows "
            f"({', '.join(core_postprocess.TRUTH_KINDS)})"
        )
    if not model.is_trees:
        for half, values in (
            ("mean", model.standardiser.mean),
            ("scale", model.standardiser.scale),
        ):
            if len(values) != width:
                return (
                    f"the standardiser's {half} has {len(values)} column(s) "
                    f"but the design names {width}"
                )
    for lead in sorted(model.models):
        expected = _lead_width(model.models[lead])
        if expected is not None and expected != width:
            return (
                f"lead {int(lead)} was fitted on {expected} column(s) but "
                f"the design names {width}"
            )
    return core_postprocess.serving_problem(model)


def document_problem(text: str, target: str) -> str | None:
    """Why ``text`` cannot be served in a ``target`` slot, or None.

    The same checks :meth:`PostprocessTable.load` makes — parse, at least
    one fitted lead, :func:`_structural_problem`, the slot's target — as
    one reason string, for a writer (``sync``) that must refuse a file
    BEFORE it replaces the one in service.
    """
    try:
        model = PostprocessModel.loads(text)
    except Exception as exc:  # noqa: BLE001 — every way a file can be junk
        return f"{type(exc).__name__}: {exc}"
    if not model.models:
        return "the document carries no fitted lead"
    reason = _structural_problem(model)
    if reason is not None:
        return reason
    if str(model.target) != str(target):
        return (
            f"the document's target is {model.target!r} but this slot "
            f"serves {str(target)!r}"
        )
    return None


class PostprocessTable:
    """The fitted model, hot-reloaded from one file.

    Cheap to construct and does no I/O until :meth:`maybe_reload` (or
    :meth:`load`) is called, so an instance on a deployment that has never
    fitted one costs nothing.
    """

    def __init__(
        self, path: Path | str | None, *, target: str = core_postprocess.TARGET_WET,
    ) -> None:
        self.path = None if path is None else Path(path)
        #: The outcome this SLOT serves (S11): ``wet`` for the display
        #: model (``postprocess.json``, what the site shows), ``onset`` for
        #: the push-only onset model. A document fitted to the other
        #: target is refused, so a mis-installed file can neither change
        #: the site nor feed the push rule the wrong probability.
        self.target = str(target)
        self._model: PostprocessModel | None = None
        self._stamp: tuple[int, int] | None = None
        self._loaded = False
        self._dirty = False

    # -- state -------------------------------------------------------------

    @property
    def model(self) -> PostprocessModel | None:
        """The loaded model, or None when there is no usable one."""
        return self._model

    @property
    def active(self) -> bool:
        """Can this table answer for anything at all?"""
        return self._model is not None and bool(self._model.models)

    @property
    def loaded(self) -> bool:
        """Has a load been attempted at all (successful or not)?"""
        return self._loaded

    @property
    def fitted_at_utc(self) -> str | None:
        """``fitted_at_utc`` of the loaded model; None without one."""
        if self._model is None:
            return None
        return self._model.fitted_at_utc or None

    @property
    def truth(self) -> Mapping[str, Any] | None:
        """The loaded model's ``truth`` header block; None without one."""
        return None if self._model is None else self._model.truth

    @property
    def truth_kind(self) -> str | None:
        """``"radar"`` / ``"gauge"``: what the loaded model was fitted
        against; None without a model."""
        return None if self._model is None else self._model.truth_kind

    @property
    def leads(self) -> list[int]:
        """The leads the loaded model carries a fit for."""
        if self._model is None:
            return []
        return sorted(int(lead) for lead in self._model.models)

    @property
    def design_leads(self) -> list[int]:
        """The leads whose raw ensemble fraction the design reads.

        The cycle needs this to know which ``raw_frac_<lead>`` columns to
        sample: a model fitted on five design leads scores nothing useful
        if the runtime only fills three of them.
        """
        if self._model is None:
            return []
        return sorted(int(lead) for lead in self._model.design_leads)

    # -- loading -----------------------------------------------------------

    def load(self) -> PostprocessModel | None:
        """Read and validate the file. Never raises; logs one line.

        **One assignment, after validation.** The parse takes seconds on
        the production model, and readers on other threads (``/forecast``,
        the routes) look at :attr:`model` meanwhile — so the new document
        is parsed and checked into a local and swapped in only when it is
        good. A file that is present but unusable keeps the model already
        in service (and says so); only a file that is GONE clears it,
        because then the operator removed it on purpose. Returns the newly
        loaded model, or None when nothing new was loaded.
        """
        self._loaded = True
        self._dirty = False
        self._stamp = None if self.path is None else _file_stamp(self.path)
        if self.path is None:
            self._model = None
            _log.info("push_postprocess_missing", path=None)
            return None
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            # Not an error: a deployment that has not fitted yet, or the
            # public instance before its first sync. The engine falls back
            # to the curve, which is the rule that shipped.
            self._model = None
            _log.info("push_postprocess_missing", path=str(self.path))
            return None
        except OSError as exc:
            self._keep_previous(f"{type(exc).__name__}: {exc}")
            return None
        model = self._parse(text)
        if model is None:
            self._keep_previous("the document failed validation")
            return None
        self._model = model
        self._log_loaded(model)
        return model

    def _keep_previous(self, why: str) -> None:
        """The new file is unusable: keep serving what is loaded, loudly."""
        if self._model is not None:
            _log.warning(
                "push_postprocess_kept_previous",
                path=str(self.path),
                error=why,
                kept_fitted_at=self.fitted_at_utc,
                slot=self.target,
            )

    def _parse(self, text: str) -> PostprocessModel | None:
        """``text`` → a model this slot can serve, or None (logged)."""
        try:
            model = PostprocessModel.loads(text)
        except Exception as exc:  # noqa: BLE001 — every way a file can be junk
            _log.warning(
                "push_postprocess_unusable",
                path=str(self.path),
                error=f"{type(exc).__name__}: {exc}",
                note="falling back to the curve-calibrated probability",
            )
            return None
        if not model.models:
            _log.warning(
                "push_postprocess_unusable",
                path=str(self.path),
                error="the document carries no fitted lead",
            )
            return None
        reason = _structural_problem(model)
        if reason is None and str(model.target) != self.target:
            reason = (
                f"the document's target is {model.target!r} but this slot "
                f"serves {self.target!r}"
            )
        if reason is not None:
            # ONE line, here, once — not one per cycle from inside
            # ``predict_table``. A document whose design does not fit its
            # own models is a permanent fallback to the curve, and a
            # permanent fallback that only announces itself in the noise
            # of every five minutes is a fallback nobody notices.
            _log.error(
                "push_postprocess_model_invalid",
                path=str(self.path),
                reason=reason,
                kind=model.kind,
                design=model.spec.version,
                protocol=model.protocol,
                columns=len(model.feature_names),
                fitted_at=model.fitted_at_utc or None,
                slot=self.target,
                note=(
                    "the push rule falls back to the single threshold"
                    if self.target == core_postprocess.TARGET_ONSET
                    else "falling back to the curve-calibrated probability"
                ),
            )
            return None
        return model

    def _log_loaded(self, model: PostprocessModel) -> None:
        _log.info(
            "push_postprocess_loaded",
            path=str(self.path),
            leads=self.leads,
            design_leads=self.design_leads,
            fitted_at=self.fitted_at_utc,
            # Which arm is in service. A document can now be a logistic or
            # a boosted ensemble, per lead or shared across them, on
            # either design; a deploy that changes it should be one grep
            # away rather than a file to go and read on the VM.
            kind=model.kind,
            design=model.spec.version,
            # And under which protocol it was fitted — which is not
            # provenance here: ``random-point`` means the model masks the
            # point's own gauge away before it scores anything, so the two
            # values answer different questions about the same numbers and
            # the log has to say which one is being served.
            protocol=model.protocol,
            # And which outcome it was fitted to — "wet within L" or a
            # gauge onset inside the scorer's window. Logged only: the
            # serving path does not branch on it.
            target=model.target,
            # What its outcomes were read from; the push limits must agree.
            truth=model.truth_kind,
            masks_own_gauge=model.masks_own_gauge,
            columns=len(model.feature_names),
        )

    def note_changed(self) -> None:
        """Ask for a re-read at the next :meth:`maybe_reload`.

        The sync task and the nightly refit call this after writing the
        file. It only sets a flag — like ``ThresholdTable.note_changed``,
        the swap happens at the one moment it is safe, which here is the
        start of a cycle rather than the middle of one.
        """
        self._dirty = True

    def maybe_reload(self) -> bool:
        """Re-read when the file moved (or a writer asked). True if it did.

        One ``stat`` per call, a JSON parse only when the stamp changed.
        """
        if self.path is None:
            if not self._loaded:
                self.load()
                return True
            return False
        stamp = _file_stamp(self.path)
        if self._loaded and not self._dirty and stamp == self._stamp:
            return False
        if self._loaded:
            _log.info(
                "push_postprocess_changed_on_disk",
                path=str(self.path), was=self._stamp, now=stamp,
            )
        self.load()
        return True

    @property
    def nan_blind_columns(self) -> frozenset[str]:
        """Design columns the loaded model never saw a NaN in (review R4a).

        A LightGBM node records ``missing_type``; ``None`` means the column
        had no missing value in that node's training rows, and a NaN served
        to it is read as 0.0 — "no rain", "no ensemble rain" — rather than
        sent down a learned default branch. A column whose EVERY split node
        is ``None`` is one the model has no missing-value handling for at
        all, so a NaN there is a silent wrong input, not an honest unknown.

        For a shared-lead design a blind ``<family>_own`` column is copied
        per lead from its per-lead sources, so the sources are what the
        rows must fill and what is named here. Empty for a logistic (it
        imputes) and without a model. Cached per loaded model object.
        """
        model = self._model
        if model is None or not model.is_trees:
            return frozenset()
        cached = self.__dict__.get("_blind")
        if cached is not None and cached[0] is model:
            return cached[1]
        names = list(model.feature_names)
        kinds: dict[int, set[int]] = {}
        for lead_model in model.models.values():
            trees = getattr(lead_model, "trees", None)
            for tree in getattr(trees, "trees", ()):
                for feature, missing in zip(tree.feature, tree.missing):
                    if feature >= 0:
                        kinds.setdefault(int(feature), set()).add(int(missing))
        blind = {
            names[index] for index, seen in kinds.items()
            if index < len(names) and seen == {0}
        }
        own = {name: sources for name, sources in model.spec.own_columns}
        for name in list(blind):
            if name in own:
                blind.discard(name)
                blind.update(str(source) for _lead, source in own[name])
        result = frozenset(blind)
        self.__dict__["_blind"] = (model, result)
        return result

    def blind_nan_counts(self, features: Mapping[str, Any]) -> dict[str, int]:
        """``{design column: NaN cells}`` over :attr:`nan_blind_columns`.

        Only non-zero counts. The design is built exactly as the predict
        builds it (``PostprocessModel.design``), once, for a whole cycle's
        table — a few hundred rows, a millisecond. Never raises: a counter
        must not cost the cycle anything.
        """
        blind = self.nan_blind_columns
        if not blind or self._model is None:
            return {}
        try:
            design = self._model.design(features)
        except Exception:  # noqa: BLE001 — a diagnostic, never the cycle
            return {}
        out: dict[str, int] = {}
        for index, name in enumerate(self._model.feature_names):
            if name in blind and index < design.shape[1]:
                count = int(np.isnan(design[:, index]).sum())
                if count:
                    out[name] = count
        return out

    # -- reading -----------------------------------------------------------

    def predict_table(
        self, features: Mapping[str, Any],
    ) -> dict[int, np.ndarray]:
        """``{lead: array}`` for a whole feature table. ``{}`` when inactive.

        One design matrix for every lead, built once — it does not depend
        on the lead being predicted. Never raises: a model that cannot
        score the columns it was handed leaves the engine on the curve,
        which is a worse probability but a working service.
        """
        if self._model is None:
            return {}
        try:
            return {
                int(lead): np.asarray(values, dtype=np.float64)
                for lead, values in self._model.predict(features).items()
            }
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "push_postprocess_predict_failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            return {}

    def predict(self, lead: int, features: Mapping[str, Any]) -> float | None:
        """One point, one lead → the post-processed probability, or None.

        ``features`` is the stored feature row (scalars, as
        ``postprocess.feature_row`` writes it); it is lifted to
        single-element columns so exactly the same transform runs as in
        the fit. ``None`` means the model has nothing to say — inactive,
        an unfitted lead, or a row it could not score.
        """
        if self._model is None or int(lead) not in self._model.models:
            return None
        columns = {
            name: np.asarray([value], dtype=np.float64)
            if not isinstance(value, str) else np.asarray([value])
            for name, value in features.items()
            if value is not None
        }
        if not columns:
            return None
        values = self.predict_table(columns).get(int(lead))
        if values is None or values.size == 0:
            return None
        out = float(values[0])
        return out if math.isfinite(out) else None

    def predict_row(
        self, features: Mapping[str, Any],
    ) -> dict[int, float | None]:
        """One point, EVERY fitted lead — ``{lead: probability | None}``.

        :meth:`predict` builds a design matrix per call, which is the right
        shape when a caller wants one lead and the wrong one when it wants
        all of them: the design does not depend on the lead being
        predicted, so asking five times over rebuilds it five times. This
        lifts the row to single-element columns ONCE and reads every lead
        off the same matrix — the single-point twin of
        :func:`build_cycle_postprocess`'s table path, and what the
        on-demand ``/forecast`` lookup is scored through.

        ``{}`` when the table is inactive; a lead whose value is not
        finite comes back ``None``, never a fabricated number.
        """
        if self._model is None:
            return {}
        columns = {
            name: np.asarray([value], dtype=np.float64)
            if not isinstance(value, str) else np.asarray([value])
            for name, value in features.items()
            if value is not None
        }
        if not columns:
            return {}
        return {
            int(lead): (
                None if values.size == 0
                else core_postprocess.finite_or_none(values[0])
            )
            for lead, values in self.predict_table(columns).items()
        }


# ---------------------------------------------------------------------------
# One cycle's answer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CyclePostprocess:
    """Features and post-processed probabilities for one cycle's points.

    Built once per radar observation, inside the cycle worker, and
    published as one immutable object so a reader on another thread can
    never pair one frame's features with another frame's probabilities.
    The arrays are tiny — a few hundred points by twenty float32 columns —
    and hold no reference to any grid.

    ``radar_ts_utc`` is what a consumer checks before trusting it: the
    push fan-out and the gauge scoreboard both refuse to attribute one
    frame's numbers to another frame's timestamp.
    """

    radar_ts_utc: datetime
    generated_at_utc: datetime
    #: Rounded ``(lat, lon)`` per row, in row order.
    keys: tuple[tuple[float, float], ...]
    #: One stored feature row per point, in row order.
    rows: tuple[dict[str, Any], ...]
    #: lead → one probability (or None) per point, in row order.
    p_post: dict[int, tuple[float | None, ...]]
    #: ``fitted_at_utc`` of the model that produced ``p_post``; None when
    #: no model was active and ``p_post`` is empty.
    fitted_at_utc: str | None = None
    #: lead → P(rain STARTS within the lead) per point, from the push-only
    #: onset model on the SAME design rows (S11). Empty without that model.
    p_onset: dict[int, tuple[float | None, ...]] = field(default_factory=dict)
    #: ``fitted_at_utc`` of the model that produced ``p_onset``; None when
    #: it is empty.
    onset_fitted_at_utc: str | None = None
    #: What the model behind ``p_post`` was fitted against, ``"radar"`` or
    #: ``"gauge"``; None when ``p_post`` is empty.
    truth: str | None = None
    #: Review R4a: ``{design column: NaN cells}`` this cycle's table handed
    #: the display model in columns it never saw a NaN in
    #: (:attr:`PostprocessTable.nan_blind_columns`), non-zero only — a
    #: diagnostic for the ``postprocess_cycle`` log line, not a value any
    #: consumer reads. ``onset_blind_nan`` is the same for the onset model.
    blind_nan: dict[str, int] = field(default_factory=dict)
    onset_blind_nan: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "_index", {key: i for i, key in enumerate(self.keys)},
        )

    @property
    def active(self) -> bool:
        """Did a model actually score this cycle?"""
        return bool(self.p_post)

    @property
    def leads(self) -> tuple[int, ...]:
        return tuple(sorted(self.p_post))

    def index_of(self, lat: float, lon: float) -> int | None:
        """Row index of a point, or None when the cycle did not serve it."""
        return getattr(self, "_index").get(point_key(lat, lon))

    def features(self, lat: float, lon: float) -> dict[str, Any] | None:
        """This point's stored feature row, or None when it was not served."""
        index = self.index_of(lat, lon)
        return None if index is None else self.rows[index]

    def probability(
        self, lat: float, lon: float, lead: int,
    ) -> float | None:
        """Post-processed P(rain within ``lead``) at a point.

        ``None`` whenever the model cannot speak for it — no model, a lead
        it was not fitted for, a point this cycle did not serve, or a row
        it could not score. The caller falls back to the served
        curve-calibrated probability and says so, per observation.
        """
        values = self.p_post.get(int(lead))
        if values is None:
            return None
        index = self.index_of(lat, lon)
        if index is None:
            return None
        return values[index]

    def onset_probability(
        self, lat: float, lon: float, lead: int,
    ) -> float | None:
        """The onset model's P(rain starts within ``lead``) at a point, or None."""
        values = self.p_onset.get(int(lead))
        if values is None:
            return None
        index = self.index_of(lat, lon)
        return None if index is None else values[index]

    def arrival_min(
        self, lat: float, lon: float, *, always: bool = False,
    ) -> float | None:
        """Minutes until rain at a point, from ``p_post``, or None.

        The number people read, see :mod:`dmi_nowcast_core.arrival`; no
        decision is taken on it. ``always`` is for a warning being sent.
        """
        index = self.index_of(lat, lon)
        if index is None:
            return None
        return point_arrival_min(
            {lead: values[index] for lead, values in self.p_post.items()},
            always=always,
        )

    def columns(self, lat: float, lon: float) -> dict[str, Any]:
        """Everything about a point, as decision-row columns.

        The feature columns plus ``p_post_<lead>`` — exactly what
        ``station_eval`` appends to a decision row so the nightly fit sees
        live rows on the same footing as the replay's — and which models
        wrote the probabilities. Empty for a point the cycle did not serve.
        """
        index = self.index_of(lat, lon)
        if index is None:
            return {}
        out = dict(self.rows[index])
        for lead, values in sorted(self.p_post.items()):
            out[core_postprocess.post_column(lead)] = values[index]
        for lead, values in sorted(self.p_onset.items()):
            out[core_postprocess.ONSET_COLUMN_TEMPLATE.format(lead=lead)] = (
                values[index]
            )
        out[MODEL_WET_COLUMN] = self.fitted_at_utc
        out[MODEL_ONSET_COLUMN] = self.onset_fitted_at_utc
        return out


def build_cycle_postprocess(
    table: PostprocessTable,
    *,
    radar_ts_utc: datetime,
    generated_at_utc: datetime,
    keys: Sequence[tuple[float, float]],
    grid_features: Mapping[str, np.ndarray],
    raw_fractions: Mapping[int, Sequence[float | None]],
    shared: Sequence[Mapping[str, Any]],
    station_radar_km: Sequence[float],
    leads: Sequence[int],
    season: str,
    hour_utc: int,
    frame_age_min: float,
    onset_table: PostprocessTable | None = None,
) -> CyclePostprocess:
    """Assemble one cycle's feature rows and score them.

    ``grid_features`` is :func:`postprocess.station_features`' output for
    the whole point list, ``raw_fractions[lead][i]`` the UNcalibrated
    ensemble fraction already read at point *i*'s product pixel, and
    ``shared[i]`` the three columns the design reads that the decision
    schema already carries (``observed_mm_h``, ``eta_min``,
    ``intensity_mm_h``). All three are in the same row order as ``keys``.

    ``shared`` feeds the model but is NOT written into the stored feature
    row: those columns have a writer already, and duplicating them would
    give a row two sources for one number.

    Scoring is one design matrix for the whole table, not one per point:
    at a few hundred points the per-point path would be a few hundred
    numpy calls per cycle for the same answer.
    """
    wanted = [int(lead) for lead in leads]
    blank: tuple[float | None, ...] = (None,) * len(keys)
    fractions = {lead: raw_fractions.get(lead, blank) for lead in wanted}
    rows = tuple(
        core_postprocess.feature_row(
            grid_features,
            index,
            raw_fractions={lead: fractions[lead][index] for lead in wanted},
            leads=wanted,
            season=season,
            hour_utc=hour_utc,
            frame_age_min=frame_age_min,
            station_radar_km=station_radar_km[index],
        )
        for index in range(len(keys))
    )
    p_post: dict[int, tuple[float | None, ...]] = {}
    p_onset: dict[int, tuple[float | None, ...]] = {}
    fitted_at: str | None = None
    onset_fitted_at: str | None = None
    truth: str | None = None
    blind_nan: dict[str, int] = {}
    onset_blind_nan: dict[str, int] = {}
    onset_active = onset_table is not None and onset_table.active
    if rows and (table.active or onset_active):
        columns = _columns_of([
            {**row, **dict(shared[index])} for index, row in enumerate(rows)
        ])

        def scored(model_table: PostprocessTable) -> dict[int, tuple]:
            return {
                int(lead): tuple(
                    core_postprocess.finite_or_none(value) for value in values
                )
                for lead, values in sorted(
                    model_table.predict_table(columns).items(),
                )
            }

        if table.active:
            p_post = scored(table)
            if p_post:
                fitted_at = table.fitted_at_utc
                truth = table.truth_kind
            blind_nan = table.blind_nan_counts(columns)
        if onset_active:
            # The push-only onset model on the same design columns: one
            # extra predict per cycle, no new feature.
            p_onset = scored(onset_table)  # type: ignore[arg-type]
            if p_onset:
                onset_fitted_at = onset_table.fitted_at_utc  # type: ignore[union-attr]
            onset_blind_nan = onset_table.blind_nan_counts(  # type: ignore[union-attr]
                columns,
            )
    return CyclePostprocess(
        radar_ts_utc=radar_ts_utc,
        generated_at_utc=generated_at_utc,
        keys=tuple(keys),
        rows=rows,
        p_post=p_post,
        fitted_at_utc=fitted_at,
        p_onset=p_onset,
        onset_fitted_at_utc=onset_fitted_at,
        truth=truth,
        blind_nan=blind_nan,
        onset_blind_nan=onset_blind_nan,
    )


# ---------------------------------------------------------------------------
# The same answer for a point nobody asked about in advance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PostprocessContext:
    """The grids and per-cycle scalars a LATE feature row needs.

    :class:`CyclePostprocess` answers for the points the cycle knew about
    when it ran — home, the subscriptions, the gauge-eval stations. The
    website's ``/forecast`` serves whatever pixel a visitor clicked, which
    is none of those, and the honest answer for that point is the model's
    number rather than the curve's. Computing it needs the very fields the
    cycle drops on its way out: the anchor rain field, the completed flow,
    and the UNcalibrated ensemble fractions that ``_calibrate_national``
    replaces.

    So the cycle keeps them, as one immutable object swapped beside
    :class:`CyclePostprocess` — and ONLY when a model is loaded, because
    without one the arrays would be resident memory answering a question
    nobody can ask: ~45 MB before review R4a (41 MB of native fields plus
    ~4 MB of raw product grids, measured on the production composite),
    plus since R4a the two previous native rain fields (~27 MB) and the
    ensemble-shape grids (~9 MB on the 432×496 product grid).
    ``radar_ts_utc`` is the same guard every other published object
    carries: a reader refuses to pair one frame's grids with another
    frame's stamp.

    The arrays are held by reference, never copied. They are the cycle's
    own, and the cycle is done with them by the time this is published.
    """

    radar_ts_utc: datetime
    generated_at_utc: datetime
    #: The cycle's ANCHOR rain field, native grid, mm/h (NaN off coverage).
    rain_mm_h: np.ndarray
    #: The COMPLETED flow the forecast was advected with, px per frame.
    vy: np.ndarray
    vx: np.ndarray
    #: lead → the RAW (uncalibrated) ensemble fraction grid, on the PRODUCT
    #: grid. The model's main predictor, and the one product the served
    #: grids no longer carry once the national curves have been applied.
    raw_fraction_grids: dict[int, np.ndarray]
    #: The leads whose ``raw_frac_<lead>`` column the row must fill.
    leads: tuple[int, ...]
    pixel_km: float
    dt_min: float
    bulk_vy: float
    bulk_vx: float
    stalled_share: float
    season: str
    hour_utc: int
    frame_age_min: float
    # -- the neighbour-gauge block (v2, S1) --------------------------------
    #
    # ``g_*`` stays null on this path — a clicked pixel has no gauge on it,
    # which is what ``g_known = 0`` says — but ``ng_*`` is exactly the
    # block that DOES have an answer for a point with no gauge: what the
    # gauges around it measured. It needs no grid, so unlike the three
    # blocks the docstring below lists as unavailable it costs the cycle
    # nothing to keep: the slot table is the one the cycle already digested
    # for its own points (~110 stations x ~40 slots of float32) and the
    # coordinates are the catalogue dict, both held by reference.
    #: The cycle's gauge read, digested
    #: (:class:`~dmi_nowcast_core.postprocess.GaugeSlotTable`), or None on a
    #: deployment with no gauge archive — in which case the block stays
    #: null, exactly as it does for the cycle's own points.
    gauge_table: Any = None
    #: ``{station_id: (lat, lon)}`` — the catalogue behind that table.
    gauge_coords: Mapping[str, tuple[float, float]] = field(
        default_factory=dict,
    )
    #: ``{rounded (lat, lon): station_id}``: how a clicked point that IS a
    #: gauge excludes its own measurement from its own neighbour features.
    gauge_stations: Mapping[tuple[float, float], str] = field(
        default_factory=dict,
    )
    #: The bulk motion AS THE ROW STORES IT — the ``bulk_kmh`` /
    #: ``bulk_dir_deg`` feature columns, float32-rounded, not a second
    #: derivation from ``bulk_vy`` / ``bulk_vx``. The neighbour block is
    #: placed in this frame and a training row was placed in the frame its
    #: own parquet carries.
    bulk_kmh: float = float("nan")
    bulk_dir_deg: float = float("nan")
    #: The gauge availability lag the block was computed under, minutes.
    gauge_lag_min: float = core_postprocess.DEFAULT_GAUGE_LAG_MIN
    # -- the history and ensemble blocks (review R4a, 2026-09-27) ----------
    #
    # Before R4a these columns were served NaN on this path, and the tree
    # models — whose nodes on them have ``missing_type`` None — read that
    # as 0: "no rain ten minutes ago", "no ensemble rain". Measured on the
    # display model that biased a clicked wet pixel by −0.04…−0.08.
    #: The anchor's rain field ONE and TWO frames earlier, native grid,
    #: mm/h, each converted with its own Z-R — exactly the arrays the
    #: cycle handed ``station_features`` for its own points. None when the
    #: cycle did not have that frame (<3 composites for the t-20 one).
    rain_prev10_mm_h: np.ndarray | None = None
    rain_prev20_mm_h: np.ndarray | None = None
    #: ``{ens_mean_<L> | ens_p90_<L> | ens_eta_spread_min: product grid}``
    #: from :func:`~dmi_nowcast_core.postprocess.ensemble_grid_features`,
    #: bit-identical at every pixel to what the cycle's point function
    #: gave a served point there. Empty when that reduction failed.
    ens_grids: Mapping[str, np.ndarray] = field(default_factory=dict)

    def missing_families(self) -> tuple[str, ...]:
        """Which R4a feature families this context cannot fill, if any.

        ``prev10`` / ``prev20`` (the history columns) and ``ensemble``
        (the ``ens_*`` block). Anything named here is served NaN on the
        on-demand path — today's pre-R4a behaviour for that family — and
        the cycle logs it once (``postprocess_point_incomplete``).
        """
        out: list[str] = []
        if self.rain_prev10_mm_h is None:
            out.append("prev10")
        if self.rain_prev20_mm_h is None:
            out.append("prev20")
        if not self.ens_grids:
            out.append("ensemble")
        return tuple(out)


def neighbour_features_for(
    context: PostprocessContext, lat: float, lon: float,
) -> dict[str, np.ndarray]:
    """The ``ng_*`` block for ONE point, off the cycle's retained gauge read.

    The same producer and the same four inputs the cycle gives it for its
    whole point list — the digested slot table, the catalogue coordinates,
    the row's own bulk motion and the availability lag — with a list of
    one. ``{}`` when the cycle kept no gauge read, which leaves every
    ``ng_*`` column null rather than a zero that would read as "no rain
    upstream".
    """
    if context.gauge_table is None:
        return {}
    return core_postprocess.neighbour_gauge_features(
        [(float(lat), float(lon))],
        context.gauge_table,
        context.gauge_coords,
        now_utc=context.generated_at_utc,
        bulk_kmh=context.bulk_kmh,
        bulk_dir_deg=context.bulk_dir_deg,
        lag_min=float(context.gauge_lag_min),
        exclude_self=[context.gauge_stations.get(point_key(lat, lon))],
    )


def score_point(
    table: PostprocessTable,
    context: PostprocessContext,
    *,
    row: float,
    col: float,
    raw_fractions: Mapping[int, float | None],
    shared: Mapping[str, Any],
    station_radar_km: float,
    lat: float | None = None,
    lon: float | None = None,
    product_pixel: tuple[int, int] | None = None,
) -> tuple[dict[int, float | None], dict[str, Any]]:
    """One point's ``({lead: p_post}, feature_row)``, computed on demand.

    The SAME two calls the cycle makes for its whole point list —
    :func:`~dmi_nowcast_core.postprocess.station_features` and
    :func:`~dmi_nowcast_core.postprocess.feature_row` — with a list of
    one. That is the point: a row assembled by a second code path would
    be a row the model was not fitted on, and the difference would be
    invisible in the output.

    ``row``/``col`` are the FRACTIONAL native index of the point,
    ``product_pixel`` its ``(row, col)`` on the product grid (the pixel
    ``raw_fractions`` were read at, and where the ``ens_*`` grids are
    read), ``raw_fractions`` the uncalibrated ensemble fractions already
    read there, and ``shared`` the three decision columns the design also
    reads (``observed_mm_h``, ``eta_min``, ``intensity_mm_h``) — the
    caller reads all of those off the pixel, because only the caller knows
    which pixel the served numbers came from.

    Cost is a 40 km corridor gather and two 5 km discs (now and ten
    minutes ago) around one point, eleven ensemble-grid lookups, plus a
    one-row design — local windows, not whole-grid passes. Measured at
    **0.42 ms per point** on the production 1728x1984 composite before
    R4a; the whole ``postprocess_point`` call (design and 300-tree
    forest included) went from a median ~1.45 ms to ~1.55 ms with R4a on
    the Mac, which is why it stays on the event loop beside the rest of
    ``/forecast``'s arithmetic rather than paying for a thread hop.

    **The history and ensemble blocks ARE here** (review R4a,
    2026-09-27). ``obs_prev10_mm_h`` / ``obs_prev20_mm_h`` /
    ``obs_max_5km_prev10_mm_h`` come from the same ``station_features``
    call, handed the previous frames the context now keeps; the ``ens_*``
    block is read at ``product_pixel`` off grids the cycle reduced from the
    ensemble before dropping it, bit-identical at every pixel to the
    cycle's own point reduction. Until R4a they were written as nulls on
    the belief that "the design imputes the training mean" — true only of
    the old logistic. The shipped tree models have ``missing_type`` None on
    those nodes, so a NaN read as 0 ("no previous rain, no ensemble rain")
    and biased a clicked wet pixel's probability low. A context that lacks
    one of them (:meth:`PostprocessContext.missing_families`) still leaves
    that family null, as before, and the cycle says so in the log.

    The ``g_*`` block is null at any point without a gauge, which is every
    point this path serves — as it is at a served point without one.

    **The neighbour block IS here** (v2, S1), given ``lat`` / ``lon``: it
    is the one gauge-derived family that has a real answer at a place with
    no gauge, it needs no grid, and the context already carries the cycle's
    own gauge read. Without the coordinates — or on a deployment with no
    gauge archive — it stays null like the three blocks above. A failure
    inside it costs the block and not the answer: ``/forecast`` would
    otherwise fall back to the curve over a gauge archive hiccup.
    """
    leads = [int(lead) for lead in context.leads]
    grid_features = core_postprocess.station_features(
        context.rain_mm_h, context.vy, context.vx,
        np.asarray([float(row)], dtype=np.float64),
        np.asarray([float(col)], dtype=np.float64),
        pixel_km=context.pixel_km,
        dt_min=context.dt_min,
        bulk_vy=context.bulk_vy,
        bulk_vx=context.bulk_vx,
        stalled_share=context.stalled_share,
        rain_prev10_mm_h=context.rain_prev10_mm_h,
        rain_prev20_mm_h=context.rain_prev20_mm_h,
    )
    if product_pixel is not None and context.ens_grids:
        prow, pcol = int(product_pixel[0]), int(product_pixel[1])
        for name, grid in context.ens_grids.items():
            grid_features[name] = np.asarray(
                [grid[prow, pcol]], dtype=np.float32,
            )
    if lat is not None and lon is not None:
        try:
            grid_features.update(
                neighbour_features_for(context, float(lat), float(lon)),
            )
        except Exception as exc:  # noqa: BLE001 — the block, never the row
            _log.warning(
                "postprocess_neighbour_features_failed",
                error=f"{type(exc).__name__}: {exc}",
            )
    features = core_postprocess.feature_row(
        grid_features, 0,
        raw_fractions={lead: raw_fractions.get(lead) for lead in leads},
        leads=leads,
        season=context.season,
        hour_utc=context.hour_utc,
        frame_age_min=context.frame_age_min,
        station_radar_km=float(station_radar_km),
    )
    scored = table.predict_row({**features, **dict(shared)})
    return scored, features


def _columns_of(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Feature rows → the column dict ``build_design`` reads.

    ``None`` becomes NaN, which is what "missing" means everywhere in the
    design; ``season`` stays a string column because the transform one-hots
    it. A column no row carries is simply absent, and ``build_design``
    treats an absent column exactly like a column of missing values.
    """
    names: list[str] = []
    for row in rows:
        for name in row:
            if name not in names:
                names.append(name)
    out: dict[str, Any] = {}
    for name in names:
        if name == "season":
            out[name] = np.asarray(
                [str(row.get(name) or "") for row in rows], dtype="<U8",
            )
        else:
            out[name] = np.asarray(
                [
                    np.nan if row.get(name) is None else float(row[name])
                    for row in rows
                ],
                dtype=np.float64,
            )
    return out


__all__ = [
    "CyclePostprocess",
    "PostprocessContext",
    "PostprocessTable",
    "ProbabilitySource",
    "build_cycle_postprocess",
    "document_problem",
    "neighbour_features_for",
    "point_key",
    "score_point",
]
