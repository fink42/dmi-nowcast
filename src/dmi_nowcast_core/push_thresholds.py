"""The fitted push thresholds document — one knob for notifications.

A subscriber picks a horizon and nothing else. The probability threshold
that horizon warns at is not a preference, it is a measurement: for each
lead, ``scripts/sweep_thresholds.py`` replays the live push rule over
recorded decision rows at every threshold on a grid, scores the result
against the rain gauges, and keeps the threshold that maximises F1 with a
minimum useful lead. This module is the contract for the small JSON file
that carries those numbers from the fit to the service.

Shape, version 1::

    {"schema_version": 1,
     "fitted_at_utc": "2026-09-05T02:11:07+00:00",
     "objective": {"metric": "f1", "min_useful_lead_min": 5,
                   "plateau_frac": 0.95, "min_warnings": 30,
                   "rearm_after_min": 60, "persistence_obs": 1,
                   "tolerance_min": 10, "dry_min": 60,
                   "onset_min_mm": 0.2},
     "window": {"from": ..., "to": ..., "days": 62, "stations": 97,
                "rows": 1841203},
     "fallback_threshold_pct": 40,
     "leads": {"20": {"threshold_pct": 45, "insufficient": false, ...}}}

**The onset AND rule (S11, optional per lead).** A lead row may also carry
``onset_threshold_pct`` (a whole percent in (0, 100)) and, beside it,
``single_threshold_pct``. The push rule at that lead is then
``p_onset >= onset_threshold_pct AND p_post >= threshold_pct``, where
``p_onset`` comes from the onset-target model (``push.onset_model_path``);
``threshold_pct`` may be 0 on such a row, which makes the rule onset-only.
``single_threshold_pct`` is the percent the classic single-threshold rule
(``p_post >= t``) falls back to for an observation with no ``p_onset`` —
absent, it is ``fallback_threshold_pct``. A table without the key is the
single-threshold rule, exactly as before. :func:`onset_rule` is the one
reader; the nightly sweep only knows single-threshold fitting and refuses
to overwrite a table that carries one (:func:`carries_onset_rule`).

Two rules make this safe to read at request time:

**A lead the table does not cover falls back.** Not an error, not a
refusal to warn — ``fallback_threshold_pct`` is the rule shipping today,
and a horizon nobody has fitted yet behaves exactly as the site behaved
before the fit existed.

**The models the limits belong to (optional).** A percent only means
something on the probabilities it was fitted on, so a document may name its
two models::

    "models": {"truth": "radar",
               "wet_fitted_at_utc": "2026-12-28T10:00:00+00:00",
               "onset_fitted_at_utc": "2026-12-28T11:00:00+00:00"}

A document without the block belongs to models without a ``truth`` header
(the gauge-fitted ones) and to no others. :func:`limits_match` is the one
test; the service serves the first file that passes it, of the table and
its ``.prev`` copy, so limits and models may arrive in either order.

**A lead with too little evidence is marked, not guessed.**
``insufficient`` is true when the sweep saw fewer than
``objective.min_warnings`` scored warnings across the whole threshold grid
at that lead. Its ``threshold_pct`` is null and
:func:`effective_threshold` falls back, because a threshold fitted on four
warnings is a story about four warnings.

:func:`apply_stability_guard` is the third rule, and it is about time
rather than shape: the fit runs nightly on a window that slides by one
day, so most refits differ from the last by noise. A lead's served
threshold moves only when the new pick is far enough away to matter and
stands on enough evidence to believe; otherwise the value already in
service stays, and every lead records which of those happened in
``guard``.

:func:`validate_thresholds` is the schema check; it returns a list of
human-readable problems, empty when the document is sound, in the same
style as ``quality_report.validate_report``. :func:`effective_threshold`
never raises and never returns None: whatever it is handed, a
subscription gets a number to compare against.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

__all__ = [
    "SCHEMA_VERSION",
    "DEFAULT_FALLBACK_THRESHOLD_PCT",
    "OBJECTIVE_SPEC",
    "OBJECTIVE_OPTIONAL_SPEC",
    "WINDOW_SPEC",
    "LEAD_SPEC",
    "DEFAULT_MIN_DELTA_PCT",
    "DEFAULT_GUARD_MIN_WARNINGS",
    "apply_stability_guard",
    "validate_thresholds",
    "validate_leads_table",
    "lead_pick",
    "effective_threshold",
    "onset_rule",
    "carries_onset_rule",
    "LoadedModels",
    "limits_match",
    "limits_truth",
    "previous_path",
    "load_thresholds",
]

#: The version the sidecar and the sweep agree on.
SCHEMA_VERSION = 1

#: What the models behind a document may have been fitted against. The same
#: two words as ``postprocess.TRUTH_KINDS``, restated so this module stays
#: free of numpy.
TRUTH_GAUGE = "gauge"
TRUTH_RADAR = "radar"
TRUTH_KINDS: tuple[str, ...] = (TRUTH_GAUGE, TRUTH_RADAR)

#: The rule shipping before any fit existed, and the answer for every lead
#: the table cannot speak for.
DEFAULT_FALLBACK_THRESHOLD_PCT = 40

#: ``objective``: what was maximised, and the rule constants the replay ran
#: under. Stored so a served threshold can always be traced back to the
#: definition of "good" that produced it.
OBJECTIVE_SPEC: dict[str, type] = {
    "metric": str,
    "min_useful_lead_min": float,
    "plateau_frac": float,
    "min_warnings": int,
    "rearm_after_min": int,
    "persistence_obs": int,
    "tolerance_min": int,
    "dry_min": int,
}

#: ``objective`` keys checked when present and never required. The onset
#: definition gained an amount rule on 2026-09-07 and the fit records it,
#: but a table fitted before it must keep loading: making the key
#: mandatory would drop every lead to ``fallback_threshold_pct`` between a
#: deploy and the next nightly refit, which is a change to who gets warned
#: made by a schema check rather than by a measurement.
OBJECTIVE_OPTIONAL_SPEC: dict[str, type] = {
    "onset_min_mm": float,
    # Which probability the percents are thresholds on (Phase H): the
    # served ``p_rain_{lead}``, or the post-processed ``p_post_{lead}``
    # the push engine decides with. Optional for the same reason
    # ``onset_min_mm`` is — a table fitted before the key existed must
    # keep loading, or a deploy would drop every lead to the fallback
    # until the next nightly refit.
    "probability_column": str,
}

#: ``window``: the evidence the fit stands on.
WINDOW_SPEC: dict[str, type] = {
    "from": str,
    "to": str,
    "days": int,
    "stations": int,
    "rows": int,
}

#: One lead's row. Counts are integers, rates are nullable floats: a rate
#: over an empty denominator is null, never 0.0.
LEAD_SPEC: dict[str, type] = {
    "threshold_pct": int,      # nullable — null with insufficient evidence
    "insufficient": bool,
    "f1": float,               # nullable
    "precision": float,        # nullable
    "recall": float,           # nullable
    "far": float,              # nullable
    "csi": float,              # nullable
    "warnings": int,
    "hits": int,
    "false_alarms": int,
    "misses": int,
    "late": int,
}

#: Which of :data:`LEAD_SPEC`'s fields may be null.
_NULLABLE_LEAD_FIELDS = frozenset(
    {"threshold_pct", "f1", "precision", "recall", "far", "csi"}
)


def _is_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _is_iso(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def _check_block(
    block: Any, spec: Mapping[str, type], where: str, problems: list[str],
    *, nullable: frozenset[str] = frozenset(),
    optional: Mapping[str, type] | None = None,
) -> None:
    if not isinstance(block, dict):
        problems.append(f"{where}: expected an object, got {type(block).__name__}")
        return
    for key, kind in {**spec, **(optional or {})}.items():
        if key not in block:
            if optional and key in optional:
                continue
            problems.append(f"{where}.{key}: missing")
            continue
        value = block[key]
        if value is None:
            if key not in nullable:
                problems.append(f"{where}.{key}: must not be null")
            continue
        if kind is bool:
            if not isinstance(value, bool):
                problems.append(f"{where}.{key}: expected true or false")
        elif kind is str:
            if not isinstance(value, str) or not value.strip():
                problems.append(f"{where}.{key}: expected a non-empty string")
            elif key in ("from", "to") and not _is_iso(value):
                problems.append(f"{where}.{key}: not an ISO timestamp")
        elif kind is int:
            if isinstance(value, bool) or not isinstance(value, int):
                problems.append(f"{where}.{key}: expected an integer")
        elif not _is_number(value):
            problems.append(f"{where}.{key}: expected a finite number")


def _check_plateau(value: Any, where: str, problems: list[str]) -> None:
    """``[lo, hi]`` whole percents in (0, 100), ``lo <= hi``, or null."""
    if value is None:
        return
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        problems.append(f"{where}: expected [lo, hi] or null")
        return
    lo, hi = value
    for edge in (lo, hi):
        if isinstance(edge, bool) or not isinstance(edge, int):
            problems.append(f"{where}: expected whole-percent integers")
            return
        if not 0 < edge < 100:
            problems.append(f"{where}: {edge} out of range (0, 100)")
            return
    if lo > hi:
        problems.append(f"{where}: lo {lo} above hi {hi}")


def validate_thresholds(doc: Any) -> list[str]:
    """Structural problems with a thresholds document, as readable lines.

    An empty list means the document is one :func:`effective_threshold`
    can be trusted with. The checks are deliberately strict about the
    things a silent misread would turn into a wrong notification rule —
    the version, the lead keys, the percent ranges — and about the one
    contradiction the writer could produce: a lead marked ``insufficient``
    that still carries a threshold.
    """
    problems: list[str] = []
    if not isinstance(doc, dict):
        return [f"thresholds: expected an object, got {type(doc).__name__}"]

    if doc.get("schema_version") != SCHEMA_VERSION:
        problems.append(
            f"schema_version: expected {SCHEMA_VERSION}, "
            f"got {doc.get('schema_version')!r}",
        )
    if not _is_iso(doc.get("fitted_at_utc")):
        problems.append("fitted_at_utc: missing or not an ISO timestamp")

    _check_block(
        doc.get("objective"), OBJECTIVE_SPEC, "objective", problems,
        optional=OBJECTIVE_OPTIONAL_SPEC,
    )
    _check_block(doc.get("window"), WINDOW_SPEC, "window", problems)

    fallback = doc.get("fallback_threshold_pct")
    if isinstance(fallback, bool) or not isinstance(fallback, int):
        problems.append("fallback_threshold_pct: expected an integer")
    elif not 0 < fallback < 100:
        problems.append(
            f"fallback_threshold_pct: {fallback} out of range (0, 100)",
        )

    leads = doc.get("leads")
    if not isinstance(leads, dict):
        problems.append("leads: expected an object keyed by lead minutes")
        return problems
    problems.extend(validate_leads_table(leads))
    if doc.get("models") is not None:
        _check_models(doc, problems)
    return problems


def _check_models(doc: Mapping[str, Any], problems: list[str]) -> None:
    """The ``models`` block: a known truth, and the fit time of each model.

    ``onset_fitted_at_utc`` may be null only when no lead uses the onset
    model.
    """
    block = doc["models"]
    if not isinstance(block, dict):
        problems.append(f"models: expected an object, got {type(block).__name__}")
        return
    if block.get("truth") not in TRUTH_KINDS:
        problems.append(f"models.truth: expected one of {', '.join(TRUTH_KINDS)}")
    if not _is_iso(block.get("wet_fitted_at_utc")):
        problems.append("models.wet_fitted_at_utc: missing or not an ISO timestamp")
    onset = block.get("onset_fitted_at_utc")
    if onset is None:
        if carries_onset_rule(doc):
            problems.append(
                "models.onset_fitted_at_utc: missing, but a lead uses the onset rule"
            )
    elif not _is_iso(onset):
        problems.append("models.onset_fitted_at_utc: not an ISO timestamp")


def validate_leads_table(leads: Mapping[str, Any], where: str = "leads") -> list[str]:
    """Problems with the ``leads`` table on its own.

    Split out because the quality report embeds this table verbatim as its
    ``thresholds.leads`` section: one definition of a well-formed lead row,
    checked identically wherever it travels.
    """
    problems: list[str] = []
    for key, entry in leads.items():
        at = f"{where}.{key}"
        if not (isinstance(key, str) and key.isdigit() and int(key) > 0):
            problems.append(f"{at}: key must be a positive whole minute")
            continue
        _check_block(
            entry, LEAD_SPEC, at, problems, nullable=_NULLABLE_LEAD_FIELDS,
        )
        if not isinstance(entry, dict):
            continue
        threshold = entry.get("threshold_pct")
        has_onset = "onset_threshold_pct" in entry
        for name in ("onset_threshold_pct", "single_threshold_pct"):
            if name not in entry:
                continue
            value = entry[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 < value < 100
            ):
                problems.append(f"{at}.{name}: expected a whole percent in (0, 100)")
        if "single_threshold_pct" in entry and not has_onset:
            problems.append(f"{at}.single_threshold_pct: only with onset_threshold_pct")
        if (
            threshold is not None
            and not isinstance(threshold, bool)
            and isinstance(threshold, int)
            # 0 is a legal p_post threshold under the onset AND rule only:
            # "onset alone decides".
            and not (0 <= threshold < 100 if has_onset else 0 < threshold < 100)
        ):
            problems.append(f"{at}.threshold_pct: out of range (0, 100)")
        if entry.get("insufficient") is True and threshold is not None:
            problems.append(
                f"{at}: insufficient evidence cannot carry a threshold",
            )
        for name in ("plateau", "radar_plateau", "agrees_with_radar"):
            if name not in entry:
                # Null, never absent: "we did not measure this" is a value
                # the reader has to be able to see.
                problems.append(f"{at}.{name}: missing (use null, never absent)")
        _check_plateau(entry.get("plateau"), f"{at}.plateau", problems)
        _check_plateau(
            entry.get("radar_plateau"), f"{at}.radar_plateau", problems,
        )
        agrees = entry.get("agrees_with_radar")
        if agrees is not None and not isinstance(agrees, bool):
            problems.append(f"{at}.agrees_with_radar: expected a boolean or null")
    return problems


def lead_pick(doc: Any, lead_min: Any) -> int | None:
    """The usable threshold a document carries for one lead, or ``None``.

    "Usable" is one definition, used by every reader: a lead row that is a
    dict, is not marked ``insufficient``, and carries a whole percent in
    (0, 100). :func:`effective_threshold` turns ``None`` into the
    fallback; the service turns it into ``source="fallback"``; the
    stability guard reads it on both the old and the new document. They
    must never disagree about which leads the table can speak for, so
    there is exactly one test.
    """
    if not isinstance(doc, dict):
        return None
    leads = doc.get("leads")
    if not isinstance(leads, dict):
        return None
    try:
        key = str(int(lead_min))
    except (TypeError, ValueError):
        return None
    entry = leads.get(key)
    if not isinstance(entry, dict) or entry.get("insufficient") is True:
        return None
    threshold = entry.get("threshold_pct")
    floor = 0 if _onset_pct(entry) is not None else 1
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, int)
        or not floor <= threshold < 100
    ):
        return None
    return threshold


def _onset_pct(entry: Any) -> int | None:
    """A lead row's usable ``onset_threshold_pct``, or None."""
    if not isinstance(entry, dict):
        return None
    value = entry.get("onset_threshold_pct")
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value < 100:
        return None
    return value


def onset_rule(doc: Any, lead_min: Any) -> tuple[int, int] | None:
    """``(onset_threshold_pct, single_threshold_pct)`` for one lead, or None.

    None means the lead is on the single-threshold rule (no onset key, an
    unusable one, or no usable ``threshold_pct`` beside it — an AND rule
    with half its numbers missing is not a rule). ``single_threshold_pct``
    is what an observation with no ``p_onset`` is judged on instead:
    the row's own value, else the document's fallback. Total, never raises.
    """
    if lead_pick(doc, lead_min) is None:
        return None
    entry = doc["leads"][str(int(lead_min))]
    onset = _onset_pct(entry)
    if onset is None:
        return None
    single = entry.get("single_threshold_pct")
    if isinstance(single, bool) or not isinstance(single, int) or not 0 < single < 100:
        single = effective_threshold({**doc, "leads": {}}, lead_min)
    return onset, int(single)


def carries_onset_rule(doc: Any) -> bool:
    """Does any lead of this document serve the onset AND rule?"""
    if not isinstance(doc, dict) or not isinstance(doc.get("leads"), dict):
        return False
    return any(onset_rule(doc, key) is not None
               for key in doc["leads"] if str(key).isdigit())


def effective_threshold(doc: Any, lead_min: Any) -> int:
    """The percent this lead warns at: its fitted pick, or the fallback.

    Total: every input has an answer. A lead the table does not carry, a
    lead whose evidence was too thin to fit, a document that is the wrong
    shape or is not a document at all — all of them return the fallback,
    which is the rule the site shipped before any of this existed. A
    notification rule that raises at request time is worse than one that
    is merely not yet tuned.
    """
    fallback = DEFAULT_FALLBACK_THRESHOLD_PCT
    if isinstance(doc, dict):
        candidate = doc.get("fallback_threshold_pct")
        if (
            not isinstance(candidate, bool)
            and isinstance(candidate, int)
            and 0 < candidate < 100
        ):
            fallback = candidate
    else:
        return fallback

    pick = lead_pick(doc, lead_min)
    return fallback if pick is None else pick


@dataclass(frozen=True)
class LoadedModels:
    """The two models a service has loaded, as the limits name them.

    A truth of None is "no such model loaded"; a model without a ``truth``
    header is ``"gauge"``.
    """

    wet_truth: str | None = None
    wet_fitted_at_utc: str | None = None
    onset_truth: str | None = None
    onset_fitted_at_utc: str | None = None


def limits_truth(doc: Any) -> str:
    """The truth of the models a document belongs to; no block, the gauges."""
    block = doc.get("models") if isinstance(doc, dict) else None
    if not isinstance(block, dict):
        return TRUTH_GAUGE
    return str(block.get("truth") or TRUTH_GAUGE)


def _same_instant(a: Any, b: Any) -> bool:
    if not (_is_iso(a) and _is_iso(b)):
        return False

    def utc(value: str) -> datetime:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)

    return utc(a) == utc(b)


def limits_match(doc: Any, models: LoadedModels) -> bool:
    """Do these limits belong to the loaded models?

    Without a ``models`` block: yes when no loaded model has a ``truth``
    header other than the gauges'. With it: the truth and the fit time of
    each model must be the loaded one's. ``onset_fitted_at_utc`` null means
    the limits do not use the onset model, which then does not matter.
    """
    if not isinstance(doc, dict):
        return False
    block = doc.get("models")
    if not isinstance(block, dict):
        return {models.wet_truth, models.onset_truth} <= {None, TRUTH_GAUGE}
    truth = limits_truth(doc)
    if models.wet_truth != truth or not _same_instant(
        block.get("wet_fitted_at_utc"), models.wet_fitted_at_utc,
    ):
        return False
    onset = block.get("onset_fitted_at_utc")
    return onset is None or (
        models.onset_truth == truth
        and _same_instant(onset, models.onset_fitted_at_utc)
    )


def previous_path(path: Path | str) -> Path:
    """Where the generation before ``path`` is kept: ``<stem>.prev<suffix>``."""
    path = Path(path)
    return path.with_name(f"{path.stem}.prev{path.suffix}")


def load_thresholds(path: Path | str | None) -> dict | None:
    """Read and validate a thresholds file; ``None`` if it is unusable.

    Unusable covers absent, unreadable, not JSON, and structurally wrong.
    The caller's job is then to say "not fitted" — the quality page nulls
    its section, the service uses the fallback — never to serve half a
    document.
    """
    if path is None:
        return None
    file = Path(path)
    if not file.is_file():
        return None
    try:
        doc = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if validate_thresholds(doc):
        return None
    return doc


# ---------------------------------------------------------------------------
# The stability guard
# ---------------------------------------------------------------------------

#: A refit must move a lead's threshold by at least this many points before
#: the change is worth making. Below it the two rules are the same rule
#: with different noise, and swapping them only changes who gets warned.
DEFAULT_MIN_DELTA_PCT = 5

#: And it must stand on at least this many scored warnings at that lead.
DEFAULT_GUARD_MIN_WARNINGS = 30


def apply_stability_guard(
    new_doc: dict,
    previous_doc: Any = None,
    *,
    min_delta_pct: int = DEFAULT_MIN_DELTA_PCT,
    min_warnings: int = DEFAULT_GUARD_MIN_WARNINGS,
) -> dict:
    """Damp a refit against the table already in service.

    The sweep runs nightly on a window that slides by one day, so most
    refits differ from the last one by a percent or two of noise. Serving
    that would mean a subscriber's rule changes under them every night for
    no measured reason. So a lead's threshold moves only when the new pick
    is **both** far enough away to matter (``min_delta_pct``) and standing
    on enough evidence to believe (``min_warnings`` scored warnings at the
    picked cell); otherwise the value already in service stays.

    Every lead records what happened in ``guard``:

    ``"first_fit"``
        Nothing was in service for this lead — the new pick ships as-is.
    ``"changed"``
        Both tests passed; the new pick replaces the old one.
    ``"kept_previous"``
        One of the tests failed. The **previous lead row** is carried over
        whole — its threshold is what ships, so its counts are the ones
        that describe what ships — with the rejected pick recorded in
        ``candidate_threshold_pct``.
    ``"insufficient"``
        The new fit produced no pick at all. The row keeps its null
        threshold and :func:`effective_threshold` falls back, which is the
        honest answer: a lead nothing could be fitted for is not a lead
        with a secretly-still-good old number.

    ``new_doc`` is not mutated; the returned document is a shallow copy
    with a fresh ``leads`` table. Everything outside ``leads`` — the
    objective, the window, the fit timestamp — is the new fit's, because
    that is what produced the document.
    """
    leads = new_doc.get("leads") if isinstance(new_doc, dict) else None
    if not isinstance(leads, dict):
        return new_doc

    out: dict[str, Any] = {}
    for key, entry in leads.items():
        row = dict(entry) if isinstance(entry, dict) else entry
        new_pick = lead_pick(new_doc, key)
        old_pick = lead_pick(previous_doc, key)
        if new_pick is None:
            if isinstance(row, dict):
                row["guard"] = "insufficient"
            out[key] = row
            continue
        if old_pick is None:
            row["guard"] = "first_fit"
            out[key] = row
            continue
        warnings = entry.get("warnings") if isinstance(entry, dict) else None
        if isinstance(warnings, bool) or not isinstance(warnings, int):
            warnings = 0
        moved_enough = abs(new_pick - old_pick) >= int(min_delta_pct)
        well_evidenced = warnings >= int(min_warnings)
        if moved_enough and well_evidenced:
            row["guard"] = "changed"
            out[key] = row
            continue
        previous_row = dict(previous_doc["leads"][key])
        previous_row["guard"] = "kept_previous"
        previous_row["candidate_threshold_pct"] = new_pick
        out[key] = previous_row

    result = dict(new_doc)
    result["leads"] = out
    return result
