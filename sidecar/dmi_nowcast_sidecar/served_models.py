"""Which models are served, seen from the quality build.

The report has to know three things about the two model files the push
service and the panel answer from: what they were fitted against (their
``truth`` header, absent = the rain gauges), when they were fitted (their
name on every decision row, ``model_wet`` / ``model_onset``), and which
limits file belongs to them. All three are read off the files here, so the
page's truth is the served models' truth and never a setting of its own.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from dmi_nowcast_core.push_thresholds import (
    TRUTH_GAUGE,
    TRUTH_RADAR,
    LoadedModels,
    limits_match,
    load_thresholds,
    previous_path,
)
from dmi_nowcast_core.warning_score import MODEL_ONSET_COLUMN, MODEL_WET_COLUMN


class ServedModelsError(ValueError):
    """The files on disk do not describe one served rule."""


def _header(path: Any) -> tuple[str | None, str | None]:
    """``(truth, fitted_at_utc)`` of a model file; Nones where there is none."""
    from dmi_nowcast_core.postprocess import truth_kind

    if path in (None, "") or not Path(path).is_file():
        return None, None
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return truth_kind(raw.get("truth")), str(raw["fitted_at_utc"])
    except Exception as exc:  # noqa: BLE001 — every way a file can be junk
        raise ServedModelsError(
            f"the served model at {path} is unreadable "
            f"({type(exc).__name__}: {exc})",
        ) from exc


def read_served_models(wet: Any = None, onset: Any = None) -> LoadedModels:
    """The served pair from its two paths. Raises on an unreadable file."""
    wet_truth, wet_at = _header(wet)
    onset_truth, onset_at = _header(onset)
    return LoadedModels(wet_truth, wet_at, onset_truth, onset_at)


def served_truth(models: LoadedModels) -> str:
    """What the pair is held against; gauges when no model is there.

    Raises :class:`ServedModelsError` when the two were fitted against
    different truths. That is a half-finished swap, and a page built in it
    would be about a rule nobody runs.
    """
    kinds = {models.wet_truth, models.onset_truth} - {None}
    if len(kinds) > 1:
        raise ServedModelsError(
            f"the served models disagree: rain is fitted on the "
            f"{models.wet_truth}, rain starts on the {models.onset_truth}",
        )
    return kinds.pop() if kinds else TRUTH_GAUGE


def limits_path(path: Any, models: LoadedModels) -> Path | None:
    """The limits file the service is on: ``path``, else its ``.prev`` copy.

    The choice ``push.thresholds.ThresholdTable`` makes. Raises
    :class:`ServedModelsError` when it finds none: the service then sends
    no rain-start notifications, and there is no rule to grade. Gauge
    models with no usable limits file at all keep the path they were
    given, and with it the fallback they always had.
    """
    path = None if path is None else Path(path)
    doc = load_thresholds(path)
    if doc is not None and limits_match(doc, models):
        return path
    if path is not None:
        older = previous_path(path)
        if limits_match(load_thresholds(older), models):
            return older
    if doc is None and limits_match({}, models):
        return path
    raise ServedModelsError(
        f"no limits file at {path} (or its previous copy) belongs to the "
        f"served models ({models})",
    )


def drop_other_models(
    table: Any, columns: Iterable[str], id_column: str,
    model_id: str | None, truth: str,
) -> Any:
    """Null the stored probabilities the served model did not write.

    ``columns`` are the probability columns ``id_column`` speaks for. A row
    naming another model loses its value, and the caller recomputes it from
    the row's features. A row naming none is older than the column: under
    the gauge truth its value stands, as it always has; under the radar
    truth it can only be the gauge models', so it goes too.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    names = table.schema.names
    present = [c for c in dict.fromkeys(columns) if c in names]
    if not present or not model_id:
        return table
    unnamed_stands = truth != TRUTH_RADAR
    if id_column in names:
        own = pc.fill_null(
            pc.equal(table.column(id_column).cast(pa.string()), model_id),
            unnamed_stands,
        )
    elif unnamed_stands:
        return table
    else:
        own = pa.array([False] * table.num_rows, pa.bool_())
    for name in present:
        column = table.column(name)
        table = table.set_column(
            names.index(name), table.schema.field(name),
            pc.if_else(own, column, pa.scalar(None, column.type)),
        )
    return table


__all__ = [
    "MODEL_ONSET_COLUMN",
    "MODEL_WET_COLUMN",
    "ServedModelsError",
    "drop_other_models",
    "limits_path",
    "read_served_models",
    "served_truth",
]
