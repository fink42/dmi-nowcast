"""The quality build, as a process that exits.

``python -m dmi_nowcast_sidecar.quality_job --config-json '{...}'``
``python -m dmi_nowcast_sidecar.quality_job --config-json '{...}' --live-only``

Everything the nightly job does — the post-processing refit, the
push-threshold fit, the report build, the atomic writes — lives here,
behind a ``main()`` that takes
its resolved inputs and outputs as one JSON document and prints a
one-line JSON summary on stdout. Nothing else is written to stdout, so a
caller can parse the last line and be sure of what it got.

Two modes
---------

``--live-only`` is the hourly refresh (``mode: "live"`` in the summary).
The document's live half — the scoreboard, the station map, the recent
warnings, the "is it raining now?" check — comes from decision rows and
a gauge store that move every 10 minutes, while its corpus half takes
minutes to fit and changes once a day. So the live mode:

* does NOT run the threshold fit, which is a nightly decision and a
  second pass over the same season of rows;
* DOES re-decide the warning scoreboard under the served rule
  (:mod:`dmi_nowcast_sidecar.served_rule`), which is the one step that
  runs on both schedules — the scoreboard is precisely what a refresh
  rebuilds, so skipping it would publish the trees' stored 40 % actions
  over the nightly build's served-rule ones an hour later;
* reads the document already on disk (``quality.out_json``) and hands it
  to the builder as ``previous``, which carries the corpus-based sections
  over unchanged — no previous document, or an unusable one, is an error
  and the good document stays exactly where it is;
* skips the markdown twin: that is the daily archive copy, and an hourly
  one would overwrite the day's file with a near-identical rewrite
  twenty-four times.

Why a separate process at all
-----------------------------

The build reads the whole evidence base into Arrow and numpy: the radar
corpus (~1.7 M rows), the station corpus (~1.5 M), every decision row of
the replay plus the live scoreboard, and the gauge store behind them.
Peak is gigabytes, and neither Arrow's memory pool nor CPython's
allocator hands that back to the kernel afterwards — a service that
builds the report in-process keeps the high-water mark for the rest of
its life. On the 12 GB VM the live sidecar went from ~0.9 GB to 5.5 GB
anon RSS after one nightly build and was then picked by the kernel's OOM
killer while a batch replay ran beside it.

A child process gives the memory back by exiting. It also means a crash,
a hang or an OOM kill inside the build is contained: the parent sees a
non-zero exit or a timeout, logs it, and the service keeps serving
yesterday's report.

Both callers come through here
------------------------------

The nightly task (``quality_report.QualityReportTask``) spawns this
module; ``sidecar/deploy/quality_report.sh`` runs the same command line
in a throwaway container for the first build. One implementation, so the
manual path and the scheduled one cannot drift.

The one thing that stays in the parent is the in-process hook: after a
successful fit the running service is told to re-read its threshold
table (``push.thresholds.ThresholdTable.note_changed``). A child process
cannot reach into the parent's objects, and it does not need to — the
file is on disk by then.

Which truth the document is held against is not a setting. The job reads it
off the served model files (:mod:`dmi_nowcast_sidecar.served_models`)
after any refit, and hands it to every step. A live refresh over a report
with the other truth fails, and so does a build while the two models or
the limits do not belong together: the old, complete report stays up until
a full build of the new kind replaces it.

Failure policy, unchanged from the in-process version: a missing input
nulls its section, a failed fit leaves the table already in service
exactly where it was, and a failed build leaves the previous report
exactly where it is. Both writes are tmp + rename in the target
directory, so a reader never sees half a document.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

#: What the parent spawns: ``sys.executable -m <this>``. Named here so the
#: task, the tests and the deploy script all quote the same string.
JOB_MODULE = "dmi_nowcast_sidecar.quality_job"

#: ``QualityInputs`` fields that carry a filesystem path.
_INPUT_PATH_FIELDS = frozenset({
    "radar_corpus",
    "station_corpus",
    "replay_dir",
    "corpus_dir",
    "persistence_json",
    "national_curves",
    "thresholds_path",
})

#: ``QualityInputs`` fields that never cross the process boundary: a
#: Python callable, and the mapping it fills in as it runs. The child
#: builds both from its own ``served_rule`` block — see :func:`run_job` —
#: so encoding them would be meaningless as well as impossible.
_INPUT_SKIP_FIELDS = frozenset({"decide_warnings", "served_rule"})

#: ``SweepOptions`` fields that carry a path, or a list of them.
_SWEEP_PATH_FIELDS = frozenset({"corpus_dir", "postprocess_model"})
_SWEEP_PATH_LIST_FIELDS = frozenset({"decisions_dirs", "radar_decisions_dirs"})
_SWEEP_TUPLE_FIELDS = frozenset(
    {"leads", "thresholds", "strata", "design_leads"},
)

#: The report sections named in the summary line, in document order.
REPORT_SECTIONS = (
    "windows", "headline", "reliability", "raining_now",
    "stations", "events", "methods",
)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def write_atomic(path: Path, text: str) -> None:
    """tmp + rename in the target directory; a reader never sees a half file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


# ---------------------------------------------------------------------------
# The config document: dataclasses across a process boundary
# ---------------------------------------------------------------------------


def _as_path(value: Any) -> Path | None:
    return None if value in (None, "") else Path(str(value))


def inputs_to_json(inputs: Any) -> dict:
    """A :class:`QualityInputs` as plain JSON types."""
    out: dict[str, Any] = {}
    for field in dataclasses.fields(inputs):
        if field.name in _INPUT_SKIP_FIELDS:
            continue
        value = getattr(inputs, field.name)
        if value is None:
            out[field.name] = None
        elif field.name in _INPUT_PATH_FIELDS:
            out[field.name] = str(value)
        elif isinstance(value, datetime):
            out[field.name] = value.isoformat()
        elif isinstance(value, (list, tuple)):
            out[field.name] = list(value)
        else:
            out[field.name] = value
    return out


def inputs_from_json(payload: dict) -> Any:
    """The :class:`QualityInputs` ``inputs_to_json`` encoded."""
    from dmi_nowcast_core.quality_report import QualityInputs

    known = {field.name for field in dataclasses.fields(QualityInputs)}
    kwargs: dict[str, Any] = {}
    for name, value in (payload or {}).items():
        if name not in known or name in _INPUT_SKIP_FIELDS:
            continue  # a newer writer, an older reader: ignore, don't crash
        if name in _INPUT_PATH_FIELDS:
            kwargs[name] = _as_path(value)
        elif name == "now":
            kwargs[name] = None if value is None else datetime.fromisoformat(value)
        elif name == "served_leads":
            kwargs[name] = None if value is None else tuple(int(v) for v in value)
        else:
            kwargs[name] = value
    return QualityInputs(**kwargs)


#: ``GaugeReliabilityOptions`` fields that carry a path, or a list of them.
_GAUGE_PATH_FIELDS = frozenset({"corpus_dir", "postprocess_model"})
_GAUGE_PATH_LIST_FIELDS = frozenset({"decisions_dirs"})
_GAUGE_TUPLE_FIELDS = frozenset({"leads", "stations", "design_leads"})


def gauge_reliability_options_to_json(options: Any) -> dict:
    """A :class:`GaugeReliabilityOptions` as plain JSON types."""
    out: dict[str, Any] = {}
    for field in dataclasses.fields(options):
        value = getattr(options, field.name)
        if field.name in _GAUGE_PATH_LIST_FIELDS:
            out[field.name] = None if value is None else [str(p) for p in value]
        elif field.name in _GAUGE_PATH_FIELDS:
            out[field.name] = None if value is None else str(value)
        elif isinstance(value, (list, tuple)):
            out[field.name] = list(value)
        else:
            out[field.name] = value
    return out


def gauge_reliability_options_from_json(payload: dict) -> Any:
    """The :class:`GaugeReliabilityOptions` the encoder above produced."""
    from .gauge_reliability import GaugeReliabilityOptions

    known = {field.name for field in dataclasses.fields(GaugeReliabilityOptions)}
    kwargs: dict[str, Any] = {}
    for name, value in (payload or {}).items():
        if name not in known:
            continue  # a newer writer, an older reader: ignore, don't crash
        if name in _GAUGE_PATH_LIST_FIELDS:
            kwargs[name] = [] if value is None else [Path(str(v)) for v in value]
        elif name in _GAUGE_PATH_FIELDS:
            kwargs[name] = _as_path(value)
        elif name in _GAUGE_TUPLE_FIELDS:
            kwargs[name] = None if value is None else tuple(value)
        else:
            kwargs[name] = value
    return GaugeReliabilityOptions(**kwargs)


#: ``ServedRuleOptions`` fields that carry a path, or a list of them.
_SERVED_PATH_FIELDS = frozenset(
    {"thresholds_path", "postprocess_model", "onset_model"},
)
_SERVED_PATH_LIST_FIELDS = frozenset({"decisions_dirs"})
_SERVED_TUPLE_FIELDS = frozenset({"design_leads"})


def served_rule_options_to_json(options: Any) -> dict:
    """A :class:`ServedRuleOptions` as plain JSON types."""
    out: dict[str, Any] = {}
    for field in dataclasses.fields(options):
        value = getattr(options, field.name)
        if field.name in _SERVED_PATH_LIST_FIELDS:
            out[field.name] = None if value is None else [str(p) for p in value]
        elif field.name in _SERVED_PATH_FIELDS:
            out[field.name] = None if value is None else str(value)
        elif isinstance(value, (list, tuple)):
            out[field.name] = list(value)
        else:
            out[field.name] = value
    return out


def served_rule_options_from_json(payload: dict) -> Any:
    """The :class:`ServedRuleOptions` the encoder above produced."""
    from .served_rule import ServedRuleOptions

    known = {field.name for field in dataclasses.fields(ServedRuleOptions)}
    kwargs: dict[str, Any] = {}
    for name, value in (payload or {}).items():
        if name not in known:
            continue  # a newer writer, an older reader: ignore, don't crash
        if name in _SERVED_PATH_LIST_FIELDS:
            kwargs[name] = [] if value is None else [Path(str(v)) for v in value]
        elif name in _SERVED_PATH_FIELDS:
            kwargs[name] = _as_path(value)
        elif name in _SERVED_TUPLE_FIELDS:
            kwargs[name] = () if value is None else tuple(value)
        else:
            kwargs[name] = value
    return ServedRuleOptions(**kwargs)


def sweep_options_to_json(options: Any) -> dict:
    """A :class:`SweepOptions` as plain JSON types."""
    out: dict[str, Any] = {}
    for field in dataclasses.fields(options):
        value = getattr(options, field.name)
        if field.name in _SWEEP_PATH_LIST_FIELDS:
            out[field.name] = None if value is None else [str(p) for p in value]
        elif field.name in _SWEEP_PATH_FIELDS:
            out[field.name] = None if value is None else str(value)
        elif isinstance(value, (list, tuple)):
            out[field.name] = list(value)
        else:
            out[field.name] = value
    return out


def sweep_options_from_json(payload: dict) -> Any:
    """The :class:`SweepOptions` ``sweep_options_to_json`` encoded."""
    from .threshold_sweep import SweepOptions

    known = {field.name for field in dataclasses.fields(SweepOptions)}
    kwargs: dict[str, Any] = {}
    for name, value in (payload or {}).items():
        if name not in known:
            continue
        if name in _SWEEP_PATH_LIST_FIELDS:
            kwargs[name] = None if value is None else [Path(p) for p in value]
        elif name in _SWEEP_PATH_FIELDS:
            kwargs[name] = None if value is None else Path(value)
        elif name in _SWEEP_TUPLE_FIELDS:
            kwargs[name] = () if value is None else tuple(value)
        else:
            kwargs[name] = value
    return SweepOptions(**kwargs)


def read_previous(path: Path) -> dict:
    """The document already on disk, for a live refresh to carry over.

    Raises rather than returning ``None`` on anything unreadable: the
    caller's only alternative would be to build without the corpus
    sections and publish nulls over good numbers. A raised error costs one
    log line and leaves the good document in place, which is the same
    failure policy as every other step here.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(
            f"a live refresh needs the previous report at {path}, "
            "and there is none: run a full build first",
        )
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 — every way a file can be junk
        raise ValueError(
            f"the previous report at {path} is unreadable "
            f"({type(exc).__name__}: {exc})",
        ) from exc
    if not isinstance(previous, dict):
        raise ValueError(
            f"the previous report at {path} is not a JSON object",
        )
    return previous


# ---------------------------------------------------------------------------
# The two steps
# ---------------------------------------------------------------------------


def _radar_limits(path: Any) -> str | None:
    """Says so when the limits file at ``path`` belongs to radar models."""
    from dmi_nowcast_core.push_thresholds import TRUTH_RADAR, limits_truth

    if path in (None, ""):
        return None
    try:
        # Not ``load_thresholds``: a file with a flaw in it is still radar's.
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if limits_truth(doc) != TRUTH_RADAR:
        return None
    return f"served table {path} belongs to models fitted on the radar"


def _radar_model(path: Any) -> str | None:
    """Says so when the model file at ``path`` was fitted on the radar."""
    from dmi_nowcast_core.postprocess import TRUTH_RADAR

    from .postprocess_fit import describe_served_model

    served = None if path in (None, "") else describe_served_model(Path(path))
    if served is None or served.truth != TRUTH_RADAR:
        return None
    return f"served model {path} was fitted on the radar"


def run_threshold_fit(
    fit: dict,
    *,
    fitter: Callable[[Any], dict] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict:
    """Refit the push thresholds and publish the guarded table.

    Returns the summary fields this step owns: ``thresholds_path`` and
    ``thresholds_guard`` on success, ``thresholds_error`` otherwise.

    Never raises. Every failure — no corpus, no rows, a sweep that blew
    up — leaves the table already in service exactly where it was, which
    is the same failure policy as the report itself.
    """
    from dmi_nowcast_core.push_thresholds import (
        apply_stability_guard,
        carries_onset_rule,
        load_thresholds,
    )

    from .threshold_sweep import SweepError, run_fit

    out = Path(fit["thresholds_out"])
    # The sweep fits on the gauges. It must neither replace limits fitted
    # on the radar nor fit new ones for a model that was.
    model_path = (fit.get("options") or {}).get("postprocess_model")
    reason = _radar_limits(out) or _radar_model(model_path)
    if reason:
        reason += "; the nightly sweep fits on the gauges only — left in place"
        if log:
            log(f"threshold_refit_skipped_radar_truth: {reason}")
        return {"thresholds_skipped": reason}
    # S11: the sweep only knows single-threshold fitting. A served table
    # that puts any lead on the onset AND rule was installed by hand from
    # the combined-rule study; overwriting it would silently drop the rule.
    # Refused before the sweep runs, like the postprocess refit guard.
    if carries_onset_rule(load_thresholds(out)):
        reason = (
            f"served table {out} carries the onset AND rule "
            "(onset_threshold_pct); the nightly sweep fits single thresholds "
            "only — left in place"
        )
        if log:
            log(f"threshold_refit_skipped_onset_rule: {reason}")
        return {"thresholds_skipped": reason}
    try:
        run = fitter or run_fit
        payload = run(sweep_options_from_json(fit.get("options") or {}))
        new_doc = payload["thresholds"]
        # The full sweep record — every cell, the picks, the radar
        # cross-check — kept beside the table when a caller asks for it.
        # The nightly job does not; the manual run does, because that one
        # is read by a human deciding whether to trust the picks.
        sweep_json = fit.get("sweep_json")
        if sweep_json:
            write_atomic(Path(sweep_json), json.dumps(payload, indent=1) + "\n")
        # Guard against the table in service, which is the file we are
        # about to overwrite — read it BEFORE the write, obviously, and
        # treat an unusable one as a first fit.
        previous = load_thresholds(out)
        doc = apply_stability_guard(
            new_doc, previous,
            min_delta_pct=int(fit.get("min_delta_pct", 5)),
            min_warnings=int(fit.get("min_warnings", 30)),
        )
        write_atomic(out, json.dumps(doc, indent=1) + "\n")
    except SweepError as exc:
        # Nothing to fit on: not a bug, and not worth a warning every
        # night while the corpus is still filling up.
        if log:
            log(f"threshold fit skipped: {exc}")
        return {"thresholds_error": str(exc)}
    except Exception as exc:  # noqa: BLE001 — the report still builds
        if log:
            log(f"threshold fit failed: {type(exc).__name__}: {exc}")
        return {"thresholds_error": f"{type(exc).__name__}: {exc}"}
    guard = {
        key: str(entry.get("guard"))
        for key, entry in (doc.get("leads") or {}).items()
        if isinstance(entry, dict)
    }
    if log:
        log(f"threshold fit done: {out} {guard}")
    return {"thresholds_path": str(out), "thresholds_guard": guard}


def run_postprocess_fit(
    fit: dict,
    *,
    fitter: Callable[[Any], dict] | None = None,
    limits_path: Any = None,
    log: Callable[[str], None] | None = None,
) -> dict:
    """Refit the gauge-trained post-processing model and publish it.

    Returns the summary fields this step owns: ``postprocess_path`` and
    ``postprocess`` (the fit's counts) on success, ``postprocess_error``
    otherwise, ``postprocess_skipped`` when the model in service is one
    this job must not touch.

    Runs BEFORE the threshold fit, and that order is the point: the
    thresholds have to be fitted on the probability the engine will decide
    with, so the model has to exist first. It also means a failed refit
    leaves BOTH the model and the thresholds on last night's pair, which
    is the consistent state — a new table fitted against an old model
    would warn at the wrong percent.

    The guard (``postprocess_fit.refit_skip_reason``) runs before anything
    is read or written: a served model this configuration could not have
    produced — a tree kind, another design, a random-point fit, or an
    operator's explicit ``fit_postprocess.hold`` — is left exactly as it
    is, with no ``.prev`` copy taken and no write attempted. The threshold
    fit then runs as usual and is fitted on THAT model's probabilities,
    which is what makes installing an offline artefact a complete
    operation rather than a change that survives until 03:40.

    ``limits_path`` is the served limits table. When it belongs to radar
    models nothing is written, even with no readable model at ``out``: a
    gauge model there would answer beside radar limits.

    Never raises. No rows, no features, no gauge truth, a model that will
    not converge: each leaves the model already in service exactly where
    it was, which is the failure policy of every other step here.
    """
    from .postprocess_fit import (
        options_from_json,
        refit_skip_reason,
        run_postprocess_fit as fit_it,
    )
    from .threshold_sweep import SweepError

    out = Path(fit["out"])
    hold = bool(fit.get("hold"))
    try:
        options = options_from_json(fit.get("options") or {})
        # Either half of the job config may carry it: the step's own block
        # (what a hand-written config says) or the options the parent built.
        hold = hold or bool(options.hold)
        reason = refit_skip_reason(out, options, hold=hold) or _radar_limits(
            limits_path,
        )
        if reason is not None:
            if log:
                event = (
                    "postprocess_refit_skipped_hold" if hold
                    else "postprocess_refit_skipped_external_model"
                )
                log(f"{event}: {reason}")
            return {"postprocess_skipped": reason}
        run = fitter or fit_it
        result = run(options)
        model = result["model"]
        # The rollback. Last night's model, kept beside tonight's before
        # it is overwritten, so undoing a bad refit is a copy rather than
        # an eight-hour re-run of the study on the VM. One file, one
        # generation deep: two would need a retention rule and nobody has
        # ever wanted the night before last.
        previous = keep_previous(out, log=log)
        # Atomic, like every other publish here: the cycle may be reading
        # this file at any instant, and a half-written model is a crash in
        # the fan-out rather than a fallback.
        write_atomic(out, model.dumps())
    except SweepError as exc:
        # Nothing to fit on: not a bug, and not worth a warning every
        # night while a corpus is still filling up.
        if log:
            log(f"postprocess fit skipped: {exc}")
        return {"postprocess_error": str(exc)}
    except Exception as exc:  # noqa: BLE001 — the report still builds
        if log:
            log(f"postprocess fit failed: {type(exc).__name__}: {exc}")
        return {"postprocess_error": f"{type(exc).__name__}: {exc}"}
    summary = dict(result.get("summary") or {})
    if log:
        log(
            f"postprocess fit done: {out} "
            f"({summary.get('rows')} row(s), leads {summary.get('leads')}, "
            f"{summary.get('kind', 'logistic')}/"
            f"{summary.get('design', 'v1')})"
        )
    return {
        "postprocess_path": str(out),
        "postprocess_previous_path": (
            None if previous is None else str(previous)
        ),
        "postprocess_fitted_at": summary.get("fitted_at_utc"),
        "postprocess": summary,
    }


#: Suffix of the one-generation rollback copy kept beside a published
#: artefact: ``postprocess.json`` → ``postprocess.prev.json``.
PREVIOUS_SUFFIX = ".prev"


def keep_previous(
    path: Path, *, log: Callable[[str], None] | None = None,
) -> Path | None:
    """Copy ``path`` to ``<stem>.prev<suffix>`` beside it. ``None`` if absent.

    Never fatal. A rollback copy that could not be made is worth a log
    line; refusing to publish tonight's model over it would be trading a
    working service for a convenience.
    """
    import shutil

    target = path.with_name(f"{path.stem}{PREVIOUS_SUFFIX}{path.suffix}")
    try:
        if not path.exists():
            return None
        shutil.copyfile(path, target)
    except OSError as exc:
        if log:
            log(f"could not keep {target.name}: {type(exc).__name__}: {exc}")
        return None
    return target


def served_models_of(
    config: dict, *, log: Callable[[str], None] | None = None,
) -> tuple[Any, str]:
    """``(models, truth)`` behind this job, from the paths its steps carry.

    A deployment that decides on the curve serves no model, and its report
    is a gauge report. An unreadable model file is not fatal to one either,
    as it never was; but a radar report must not be replaced by a gauge one
    because of a bad file, so then the error stands and the report on disk
    stays.
    """
    from dmi_nowcast_core.push_thresholds import LoadedModels
    from dmi_nowcast_core.quality_report import (
        TRUTH_GAUGE,
        TRUTH_RADAR,
        report_truth,
    )

    from .served_models import (
        ServedModelsError,
        read_served_models,
        served_truth,
    )

    served = (config.get("served_rule") or {}).get("options") or {}
    gauge = (config.get("gauge_reliability") or {}).get("options") or {}
    wet = onset = None
    if served:
        if served.get("probability_source") == "postprocess":
            wet, onset = served.get("postprocess_model"), served.get("onset_model")
    elif gauge.get("probability_column"):
        wet = gauge.get("postprocess_model")
    try:
        models = read_served_models(wet, onset)
    except ServedModelsError as exc:
        try:
            on_disk = read_previous(Path(config["quality"]["out_json"]))
        except ValueError:
            on_disk = {}
        if report_truth(on_disk) == TRUTH_RADAR:
            raise
        if log:
            log(f"served models: {exc}; a gauge report, as before")
        return LoadedModels(), TRUTH_GAUGE
    truth = served_truth(models)
    if log:
        log(f"served models: held against the {truth}")
    return models, truth


def run_gauge_reliability(
    block: dict,
    *,
    truth: str = "gauge",
    scorer: Callable[[Any], dict | None] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict | None:
    """The page's reliability curve, scored on the decision rows. ``None`` on
    any failure, which the builder reads as "fall back to the station
    corpus" (gauge truth) or "not measured" (radar truth).

    Deliberately total. This is one section of a document whose whole
    premise is that a missing input nulls its own section and nothing
    else; a build that died because a decision tree was unreadable would
    take the scoreboard, the station map and the freshness stamps down
    with it for the sake of one diagram.
    """
    options = dataclasses.replace(
        gauge_reliability_options_from_json(block.get("options") or {}),
        truth=truth,
    )
    score = scorer
    if score is None:
        from .gauge_reliability import gauge_reliability_from_decisions

        def score(opts: Any) -> dict | None:
            return gauge_reliability_from_decisions(opts, log=log)

    try:
        result = score(options)
    except Exception as exc:  # noqa: BLE001 — see the docstring
        if log:
            log(
                "gauge reliability failed, falling back to the station "
                f"corpus: {type(exc).__name__}: {exc}"
            )
        return None
    if log:
        curves = (result or {}).get("curves") or []
        log(
            f"gauge reliability: {len(curves)} lead(s) scored on "
            f"{(result or {}).get('probability_column')}"
            if curves else "gauge reliability: nothing scored"
        )
    return result or None


def build_served_rule_decider(
    block: dict,
    inputs: Any,
    *,
    log: Callable[[str], None] | None = None,
) -> Any:
    """The scoreboard's served-rule hook, or ``None``.

    ``None`` when the step is off, when it has no decision trees to read,
    or when constructing it failed — all three of which mean the
    scoreboard falls back to the stored ``notify`` rows, which is the
    behaviour that shipped and is labelled "as recorded" in ``methods``.

    ``coverage_gap_min`` is taken from the report's OWN inputs rather
    than from the block: the state machine must reset at the same
    instants the coverage runs break, and two settings for one gap is one
    too many.
    """
    if not block.get("enabled"):
        return None
    try:
        from .served_rule import ServedRuleDecider

        options = served_rule_options_from_json(block.get("options") or {})
        if not options.decisions_dirs:
            return None
        options = dataclasses.replace(
            options, coverage_gap_min=int(inputs.coverage_gap_min),
            truth=inputs.truth,
        )
        return ServedRuleDecider(options, log=log)
    except Exception as exc:  # noqa: BLE001 — one section, not the build
        if log:
            log(
                "served rule: cannot be built, scoring the stored actions "
                f"instead ({type(exc).__name__}: {exc})"
            )
        return None


def run_job(
    config: dict,
    *,
    live_only: bool = False,
    builder: Callable[..., dict] | None = None,
    renderer: Callable[[dict], str] | None = None,
    fitter: Callable[[Any], dict] | None = None,
    postprocess_fitter: Callable[[Any], dict] | None = None,
    gauge_scorer: Callable[[Any], dict | None] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict:
    """The whole job: refit, fit, build, write, summarise.

    ``live_only`` is the hourly refresh described in the module
    docstring: no fit, no markdown twin, and the builder is handed the
    document already on disk so it can carry the corpus-based sections
    over instead of refitting them.

    The injectables exist for the tests, which exercise the wiring — the
    guard, the atomic writes, the summary — without a corpus on disk.
    Production passes none of them and gets the real builder.

    Raises whatever the builder raises, and whatever reading the previous
    document raises: a build that fails must not overwrite the report
    that is already on disk, and the caller (the parent task, or
    :func:`main`) is what turns that into a log line.
    """
    from dmi_nowcast_core.quality_report import (
        build_quality_report,
        render_markdown,
        validate_report,
    )

    from .served_models import limits_path

    build = builder or build_quality_report
    render = renderer or render_markdown
    quality = config["quality"]
    path = Path(quality["out_json"])

    # The fit first, so the builder is handed tonight's table and
    # ``quality.json``'s thresholds section describes the rule the service
    # is on as of now. Nightly only: which threshold each horizon warns at
    # is a once-a-day decision, and refitting it hourly would both cost a
    # second pass over the season and make the served rule jitter.
    fit_summary: dict = {}
    # The post-processing model first of all, so the threshold sweep
    # below is fitted on tonight's probability rather than last night's.
    # Nightly only, for the same reason the threshold fit is: it is a
    # once-a-day decision and an hourly refit would make the served rule
    # jitter under the subscribers.
    post = config.get("fit_postprocess") or {}
    if post.get("enabled") and not live_only:
        fit_summary.update(
            run_postprocess_fit(
                post, fitter=postprocess_fitter,
                limits_path=(config.get("fit") or {}).get("thresholds_out"),
                log=log,
            ),
        )
    fit = config.get("fit") or {}
    if fit.get("enabled") and not live_only:
        fit_summary.update(run_threshold_fit(fit, fitter=fitter, log=log))

    # What the page is held against, read off the files the service serves
    # from — after the refit, so it is tonight's model that says it.
    models, truth = served_models_of(config, log=log)

    # The page's gauge reliability curve, scored on the probability the
    # site serves rather than on the station corpus's curve (Phase H).
    # Nightly only: it is a corpus-sized read, and the hourly refresh
    # carries the whole reliability section over from the last full build.
    gauge_block: dict | None = None
    gauge = config.get("gauge_reliability") or {}
    if gauge.get("enabled") and not live_only:
        gauge_block = run_gauge_reliability(
            gauge, truth=truth, scorer=gauge_scorer, log=log,
        )

    inputs = inputs_from_json(quality.get("inputs") or {})
    # The limits the service is on with these models, and the same file for
    # the page's table and for the rule the scoreboard is re-decided under.
    served = dict(config.get("served_rule") or {})
    if served.get("enabled"):
        options = dict(served.get("options") or {})
        limits = limits_path(_as_path(options.get("thresholds_path")), models)
        if limits != _as_path(options.get("thresholds_path")):
            options["thresholds_path"] = str(limits)
            inputs = dataclasses.replace(inputs, thresholds_path=limits)
            served["options"] = options
            if log:
                log(f"limits: {limits} belongs to the served models")
    inputs = dataclasses.replace(inputs, truth=truth)

    # The warning scoreboard, re-decided under the rule the push service
    # actually runs. Unlike every other step here it runs on BOTH
    # schedules: the scoreboard, the station map and the recent warnings
    # are precisely what a live refresh rebuilds, so a refresh that
    # skipped this would publish the stored 40 % actions over the nightly
    # build's served-rule ones an hour later.
    decider = build_served_rule_decider(served, inputs, log=log)
    if decider is not None:
        inputs = dataclasses.replace(
            inputs,
            decide_warnings=decider,
            # The very dict the hook fills in as it reads. The builder
            # scores the decisions before it writes ``methods``, so by
            # the time this is read it says what actually happened.
            served_rule=decider.stats,
        )

    if log:
        log(f"building the report (mode={'live' if live_only else 'full'})")
    if live_only:
        report = build(inputs, live_only=True, previous=read_previous(path))
    elif gauge_block is not None:
        # Passed only when there IS one: an injected test builder takes
        # the inputs and nothing else, and a keyword it never asked for
        # would be a TypeError rather than a fallback.
        report = build(
            inputs, **{f"{truth}_reliability": gauge_block},
        )
    else:
        report = build(inputs)
    problems = validate_report(report)
    payload = json.dumps(report, indent=1, sort_keys=False)
    write_atomic(path, payload)

    markdown_dir = quality.get("markdown_dir")
    if markdown_dir is not None and not live_only:
        # Stamped by the day of the FULL build, which on this path is
        # this build — a live refresh never reaches here.
        built = report.get("built_at_utc") or report.get("generated_at_utc")
        stamp = str(built or "")[:10] or (
            datetime.now(timezone.utc).date().isoformat()
        )
        try:
            write_atomic(Path(markdown_dir) / f"{stamp}.md", render(report))
        except Exception as exc:  # noqa: BLE001 — the archive twin is a nicety
            if log:
                log(f"markdown twin failed: {type(exc).__name__}: {exc}")

    summary = {
        "ok": True,
        # Which half of the document this run rebuilt. Additive: a reader
        # that does not know the key sees the same summary it always did.
        "mode": "live" if live_only else "full",
        # Additive: what the document is held against.
        "truth": truth,
        "path": str(path),
        "bytes": len(payload.encode("utf-8")),
        "sections": [
            key for key in REPORT_SECTIONS
            if isinstance(report, dict) and report.get(key) is not None
        ],
        "schema_problems": problems,
        "thresholds_path": None,
        "thresholds_guard": {},
        "thresholds_error": None,
        # Additive (S11): why the threshold refit did NOT run — the served
        # table carries the onset AND rule the sweep cannot fit.
        "thresholds_skipped": None,
        # Additive (Phase H): where the refit model landed, its stamp, and
        # its counts. Null throughout when the step is off or skipped.
        "postprocess_path": None,
        "postprocess_previous_path": None,
        "postprocess_fitted_at": None,
        "postprocess": {},
        "postprocess_error": None,
        # Additive: why the refit did NOT run, when a model this job could
        # not have produced is in service (or the operator has held it).
        # Not an error — the intended steady state once an offline artefact
        # is installed — so it is its own field.
        "postprocess_skipped": None,
        # Additive (Phase H): which probability column the page's gauge
        # curve was scored on and how many leads it covers. Null when the
        # step is off, skipped, or fell back to the station corpus — which
        # is a fact worth being able to read off the summary line rather
        # than inferring from the document.
        "gauge_reliability": (
            None if gauge_block is None else {
                "probability_column": gauge_block.get("probability_column"),
                "leads": [
                    int(curve["lead_min"])
                    for curve in gauge_block.get("curves") or []
                ],
                "rows": (gauge_block.get("window") or {}).get("rows"),
                "stations": (gauge_block.get("window") or {}).get("points"),
                # stored / computed-from-features / excluded, so the
                # operator can see at a glance whether the replay tree
                # actually made it into the diagram.
                "fill": gauge_block.get("fill"),
                # Whether the diagram measures the service or describes a
                # fit: "out-of-fold" (stored write-backs of the served
                # model), "stored" (values the rows store, none computed
                # here), "in-sample" (some computed here by the served
                # model) or "served" (the curve path).
                "calibration": gauge_block.get("calibration"),
                "sources": gauge_block.get("sources"),
                "cv_folds": gauge_block.get("cv_folds"),
                "in_sample_fallbacks": gauge_block.get("in_sample_fallbacks"),
            }
        ),
        # Additive: the rule the warning scoreboard was re-decided under,
        # and the counts behind it. ``None`` when the scoreboard counted
        # the stored actions instead — which is a fact worth reading off
        # the summary line rather than inferring from the document.
        "served_rule": None if decider is None else dict(decider.stats),
        "error": None,
    }
    summary.update(fit_summary)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _read_config(value: str) -> dict:
    """The job config: inline JSON, ``@path`` to a file, or ``-`` for stdin."""
    if value == "-":
        text = sys.stdin.read()
    elif value.startswith("@"):
        text = Path(value[1:]).read_text(encoding="utf-8")
    else:
        text = value
    config = json.loads(text)
    if not isinstance(config, dict) or "quality" not in config:
        raise ValueError("job config must be an object carrying 'quality'")
    return config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"python -m {JOB_MODULE}",
        description="Build quality.json (and optionally refit the push "
                    "thresholds) in a process that exits afterwards.",
    )
    parser.add_argument(
        "--config-json", required=True,
        help="the resolved job config as JSON: inline, @file, or - for stdin",
    )
    parser.add_argument(
        "--live-only", action="store_true",
        help="refresh only the live sections, carrying the corpus-based "
             "ones over from the report already at quality.out_json; "
             "skips the threshold fit and the markdown twin",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the job described by ``--config-json``; print one JSON line.

    Exit 0 when the report was written, 1 otherwise. Progress goes to
    stderr so stdout carries exactly one thing: the summary the parent
    parses.
    """
    args = build_parser().parse_args(argv)

    def log(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    try:
        config = _read_config(args.config_json)
        summary = run_job(config, live_only=args.live_only, log=log)
    except Exception as exc:  # noqa: BLE001 — the exit code is the contract
        traceback.print_exc(file=sys.stderr)
        summary = {
            "ok": False,
            "mode": "live" if args.live_only else "full",
            "path": None,
            "bytes": 0,
            "sections": [],
            "schema_problems": [],
            "thresholds_path": None,
            "thresholds_guard": {},
            "thresholds_error": None,
            "thresholds_skipped": None,
            "postprocess_path": None,
            "postprocess_previous_path": None,
            "postprocess_fitted_at": None,
            "postprocess": {},
            "postprocess_error": None,
            "postprocess_skipped": None,
            "served_rule": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0 if summary.get("ok") else 1


__all__ = [
    "JOB_MODULE",
    "REPORT_SECTIONS",
    "build_parser",
    "build_served_rule_decider",
    "inputs_from_json",
    "inputs_to_json",
    "main",
    "read_previous",
    "redirect_structlog_to_stderr",
    "run_job",
    "run_postprocess_fit",
    "run_threshold_fit",
    "served_models_of",
    "served_rule_options_from_json",
    "served_rule_options_to_json",
    "sweep_options_from_json",
    "sweep_options_to_json",
    "write_atomic",
]


def redirect_structlog_to_stderr() -> None:
    """Keep stdout clean for the summary line.

    Anything in the tree that logs through structlog would otherwise
    print to stdout under the default configuration and corrupt the one
    line the parent parses. Called only when this module IS the process —
    it mutates global logging state, which a caller inside another
    program has every right not to want.
    """
    try:
        import structlog

        structlog.configure(
            logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        )
    except Exception:  # noqa: BLE001 — logging setup must never fail the job
        pass


if __name__ == "__main__":  # pragma: no cover — exercised as a subprocess
    redirect_structlog_to_stderr()
    raise SystemExit(main())
