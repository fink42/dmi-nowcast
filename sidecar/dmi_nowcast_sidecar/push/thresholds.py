"""The fitted threshold table, as the running service reads it (Phase G).

A subscriber chooses a horizon. The probability that horizon warns at is
not theirs to choose: it is fitted nightly by
``dmi_nowcast_sidecar.threshold_sweep`` against the rain gauges and lands
in a small JSON file (``dmi_nowcast_core.push_thresholds`` is its
contract). This class is the read side of that file.

It follows the national-curves pattern in ``compute.CycleEngine`` exactly,
for the same reasons:

* the file is replaced under a running process — by the nightly fit on the
  private instance, by the ``sync`` task on the public one — so a
  ``(mtime_ns, size)`` stamp is compared before each fan-out and the
  document is re-read only when it moved;
* the sync task calls :meth:`note_changed` after writing, so a rewrite
  within the same second (or on a filesystem with coarse timestamps) is
  still picked up;
* and every failure mode degrades to the fallback rather than raising.
  Missing file, unreadable file, JSON that is not a threshold document —
  all of them mean "not fitted yet", which is the rule the site shipped
  before the fit existed, plus one log line.

One thing does not degrade to the fallback: limits that belong to other
models. A percent fitted on one model means nothing on another, so when the
table is told which models are loaded it serves the first file that belongs
to them, of the table and its ``.prev`` copy (``push_thresholds.limits_match``).
That lets the limits and the two models arrive in any order. With neither,
:attr:`ThresholdTable.limits_mismatch` is set, the error is logged, and the
callers send nothing until a matching file is there.

:meth:`effective` answers with the number *and* where it came from, so the
subscribe response and the ``push_eval`` log line can both say which rule
a subscriber is actually on.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import structlog

from dmi_nowcast_core.push_thresholds import (
    DEFAULT_FALLBACK_THRESHOLD_PCT,
    LoadedModels,
    effective_threshold,
    lead_pick,
    limits_match,
    load_thresholds,
    onset_rule,
    previous_path,
)

_log = structlog.get_logger(__name__)

#: Where :meth:`ThresholdTable.effective` says a number came from.
#: ``"table"`` is a fitted pick, ``"fallback"`` is the shipped default for
#: a lead the table cannot speak for. (A third source, ``"override"``,
#: belongs to the subscription rather than the table — see
#: ``push.service``.)
Source = str


def _file_stamp(path: Path) -> tuple[int, int] | None:
    """``(mtime_ns, size)``, or None when the file is not there.

    Both halves, exactly as ``compute._file_stamp``: a same-second rewrite
    on a filesystem with coarse timestamps would otherwise look unchanged.
    """
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def loaded_models(engine: Any, probability_source: str) -> LoadedModels | None:
    """The models ``engine`` decides with, for :class:`ThresholdTable`.

    ``None`` until the engine has tried to load them, which is before its
    first cycle: nothing can be said about a match then. An instance set to
    decide on the curve uses no model, whatever is loaded.
    """
    if probability_source != "postprocess":
        return LoadedModels()
    wet = getattr(engine, "postprocess", None)
    onset = getattr(engine, "onset_postprocess", None)
    return models_of(wet, onset)


def models_of(wet: Any, onset: Any) -> LoadedModels | None:
    """:class:`LoadedModels` from the two ``PostprocessTable`` slots."""
    if wet is None or not getattr(wet, "loaded", False):
        return None
    return LoadedModels(
        wet_truth=getattr(wet, "truth_kind", None),
        wet_fitted_at_utc=getattr(wet, "fitted_at_utc", None),
        onset_truth=getattr(onset, "truth_kind", None),
        onset_fitted_at_utc=getattr(onset, "fitted_at_utc", None),
    )


def _usable_leads(doc: Any) -> list[int]:
    """The leads a document carries a usable pick for."""
    leads = doc.get("leads") if isinstance(doc, dict) else None
    if not isinstance(leads, dict):
        return []
    return sorted(
        int(key) for key in leads
        if isinstance(key, str) and key.isdigit()
        and lead_pick(doc, key) is not None
    )


class ThresholdTable:
    """The fitted horizon → threshold table, hot-reloaded from one file.

    Cheap to construct and does no I/O until :meth:`maybe_reload` (or
    :meth:`load`) is called, so an instance with push disabled costs
    nothing.
    """

    def __init__(
        self, path: Path | str | None, *,
        models: Callable[[], LoadedModels | None] | None = None,
    ) -> None:
        self.path = None if path is None else Path(path)
        #: Says which models the limits must belong to; None, or an answer
        #: of None, means nobody can tell and the file is taken as it is.
        self._models = models
        self._for: LoadedModels | None = None
        self._mismatch = False
        self._doc: dict | None = None
        self._stamp: tuple | None = None
        self._loaded = False
        self._dirty = False

    # -- state -------------------------------------------------------------

    @property
    def document(self) -> dict | None:
        """The loaded document, or None when there is no usable one."""
        return self._doc

    @property
    def loaded(self) -> bool:
        """Has a load been attempted at all (successful or not)?"""
        return self._loaded

    @property
    def limits_mismatch(self) -> bool:
        """No file here belongs to the loaded models: nothing may be sent
        on this table (a subscription's own percent still applies)."""
        return self._mismatch

    @property
    def fitted_at_utc(self) -> str | None:
        """``fitted_at_utc`` of the loaded table; None without one."""
        if not isinstance(self._doc, dict):
            return None
        value = self._doc.get("fitted_at_utc")
        return value if isinstance(value, str) else None

    @property
    def fallback_threshold_pct(self) -> int:
        """The percent every unfitted lead warns at."""
        if isinstance(self._doc, dict):
            candidate = self._doc.get("fallback_threshold_pct")
            if (
                not isinstance(candidate, bool)
                and isinstance(candidate, int)
                and 0 < candidate < 100
            ):
                return candidate
        return DEFAULT_FALLBACK_THRESHOLD_PCT

    @property
    def leads(self) -> list[int]:
        """The leads the loaded table carries a usable pick for."""
        return _usable_leads(self._doc)

    # -- loading -----------------------------------------------------------

    def load(self) -> dict | None:
        """Read and validate the file. Never raises; logs one line.

        The routes and the fan-out share this table, so the answer is worked
        out first and swapped in at the end.
        """
        self._dirty = False
        stamp = self._stamps()
        models = None if self._models is None else self._models()
        doc, mismatch = self._choose(models)
        self._doc, self._mismatch = doc, mismatch
        self._stamp, self._for, self._loaded = stamp, models, True
        return doc

    def _choose(self, models: LoadedModels | None) -> tuple[dict | None, bool]:
        """``(document, mismatch)`` for these models; logs one line."""
        path = self.path
        doc = load_thresholds(path)
        if models is not None and not (
            doc is not None and limits_match(doc, models)
        ):
            prev = None if path is None else previous_path(path)
            older = load_thresholds(prev)
            if older is not None and limits_match(older, models):
                _log.warning(
                    "push_thresholds_previous_in_use",
                    path=str(prev),
                    fitted_at=older.get("fitted_at_utc"),
                    note="the newer table is missing or belongs to other models",
                )
                return older, False
            if doc is not None or not limits_match({}, models):
                _log.error(
                    "push_thresholds_mismatch",
                    path=None if path is None else str(path),
                    limits_fitted_at=None if doc is None else doc.get("fitted_at_utc"),
                    limits_models=None if doc is None else doc.get("models"),
                    wet_truth=models.wet_truth,
                    wet_fitted_at=models.wet_fitted_at_utc,
                    onset_truth=models.onset_truth,
                    onset_fitted_at=models.onset_fitted_at_utc,
                    note="no limits belong to the loaded models; no rain-start "
                         "notifications until they do",
                )
                return None, True
            # No table at all, and models from before tables named theirs:
            # the shipped fallback, as ever.
        if doc is None:
            _log.info(
                "push_thresholds_missing",
                path=None if path is None else str(path),
                fallback_threshold_pct=DEFAULT_FALLBACK_THRESHOLD_PCT,
            )
        else:
            _log.info(
                "push_thresholds_loaded",
                path=str(path),
                leads=_usable_leads(doc),
                fitted_at=doc.get("fitted_at_utc"),
                fallback_threshold_pct=doc.get("fallback_threshold_pct"),
            )
        return doc, False

    def note_changed(self) -> None:
        """Ask for a re-read at the next :meth:`maybe_reload`.

        The sync task and the nightly fit call this after writing the
        file. It only sets a flag — like ``note_curves_changed``, the swap
        happens at the one moment it is safe, which here is the start of a
        fan-out rather than the middle of one.
        """
        self._dirty = True

    def _stamps(self) -> tuple | None:
        """The files whose change means a re-read: the table, and its
        previous copy when that one may have to answer."""
        if self.path is None:
            return None
        if self._models is None:
            return (_file_stamp(self.path),)
        return (_file_stamp(self.path), _file_stamp(previous_path(self.path)))

    def maybe_reload(self) -> bool:
        """Re-read when a file moved, the loaded models changed, or a
        writer asked. True if it did.

        A ``stat`` or two per call, a JSON parse only when something changed.
        """
        models = None if self._models is None else self._models()
        if self.path is None:
            if not self._loaded or models != self._for:
                self.load()
                return True
            return False
        stamp = self._stamps()
        if (
            self._loaded and not self._dirty
            and stamp == self._stamp and models == self._for
        ):
            return False
        if self._loaded and stamp != self._stamp:
            _log.info(
                "push_thresholds_changed_on_disk",
                path=str(self.path),
                was=self._stamp,
                now=stamp,
            )
        self.load()
        return True

    # -- reading -----------------------------------------------------------

    def effective(self, lead_min: object) -> tuple[int, Source]:
        """``(percent, source)`` for one horizon. Total, never raises.

        ``source`` is ``"table"`` when the loaded document carries a
        usable pick for this lead and ``"fallback"`` otherwise — a lead
        the fit skipped, a lead with too little evidence, or no table at
        all. The number is always one a subscription can be evaluated
        against.
        """
        doc = self._doc
        threshold = effective_threshold(doc, lead_min)
        try:
            key = str(int(lead_min))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return threshold, "fallback"
        source: Source = "table" if lead_pick(doc, key) is not None else "fallback"
        return threshold, source

    def onset_rule(self, lead_min: object) -> tuple[int, int] | None:
        """``(onset_threshold_pct, single_threshold_pct)`` when this lead is
        on the onset AND rule (S11), else None. Total, never raises."""
        return onset_rule(self._doc, lead_min)

    def headline(
        self, lead_min: object, *, onset_active: bool = True,
    ) -> tuple[int, Source, int | None]:
        """``(percent, source, onset_percent)`` a subscriber is SHOWN.

        On the single rule it is :meth:`effective`. On the onset AND rule
        the one percent the site can show is the onset threshold — the
        p_post half may be 0 ("onset alone decides"), which as a headline
        would read "warns at 0 %". With no onset model loaded
        (``onset_active`` False) every observation falls back to the single
        rule, so that is what is shown.
        """
        threshold, source = self.effective(lead_min)
        rule = self.onset_rule(lead_min)
        if rule is None:
            return threshold, source, None
        onset, single = rule
        if not onset_active:
            return single, source, None
        return onset, source, onset

    def snapshot(
        self, leads: object, *, onset_active: bool = True,
    ) -> dict[str, dict]:
        """``{"20": {"threshold_pct": 45, "source": "table"}, ...}``.

        What ``GET /api/push/options`` serves: every offered horizon with
        the rule it is on right now, so the browser never has to guess and
        an operator can diff what is served against what was fitted. A lead
        on the onset AND rule (S11) also carries ``onset_threshold_pct`` and
        ``post_threshold_pct``; its ``threshold_pct`` is :meth:`headline`'s.
        """
        out: dict[str, dict] = {}
        for lead in leads:  # type: ignore[union-attr]
            threshold, source, onset = self.headline(
                lead, onset_active=onset_active,
            )
            row: dict = {"threshold_pct": threshold, "source": source}
            if onset is not None:
                row["onset_threshold_pct"] = onset
                row["post_threshold_pct"] = self.effective(lead)[0]
            out[str(int(lead))] = row
        return out


__all__ = ["ThresholdTable", "loaded_models", "models_of"]
