#!/usr/bin/env python3
"""Can a simple rule over BOTH probabilities beat the served push rule?

Two out-of-fold probabilities exist per decision row: ``p_post_{L}`` (the
served model, "gauge wet within L") and ``p_onset_{L}`` (the onset model,
"rain STARTS within L"). This study replays a few simple rules over both:

* ``served`` — ``p_post >= b`` at the shipped threshold (the reference);
* ``onset``  — ``p_onset >= a``;
* ``or``     — ``p_onset >= a  OR  p_post >= b``;
* ``and``    — ``p_onset >= a  AND p_post >= b`` (does p_post filter the
  early low-p onset fires?);
* ``blend``  — ``w * p_onset + (1 - w) * p_post >= t`` (the smooth middle
  between the two; only with ``--blend``).

How a rule reaches the engine: each row's fire decision is computed with
the engine's own comparison (``p >= pct / 100``) and handed to
``push.engine.evaluate`` as an indicator probability (1.0 = fire, 0.0 =
not, NaN = a row with a missing input, skipped exactly as a null
probability is) at threshold 50 %. The state machine only ever reads
``over``, so this is the rule, not an approximation of it: the served cell
run this way must reproduce the sweep's counts EXACTLY (the sanity gate).
Replay is ``eta_revision_study.replay_pushes`` (a line-for-line mirror of
``threshold_sweep.replay_station``); truth is ``threshold_sweep.
gauge_truth``; grading is ``warning_score.score_warnings`` with the
sweep's settings, including the gauge's ``KnownGrid``: a warning that
claimed nothing over a gauge hole is ``unscorable`` (review R5), out of
every rate and counted in its own slot.

Selection is leave-one-month-out: for each held-out month a family's
parameters are chosen on the other months by "max F1 subject to precision
>= served AND recall >= served (both on the training months); if no cell
qualifies, max F1", and the chosen cell scores the held-out month. The
out-of-fold counts pool over months. CIs are a paired day-block bootstrap
of the OOF rule minus served.

``--truth radar`` grades every warning by the radar at the place instead
(``dmi_nowcast_core.radar_truth``, from the rows' own ``observed_mm_h``): a
warning is right when rain starts there in ``(t, t + L + 10]``. No gauge
store is read. ``--served`` states today's rule per lead, and
``--served-post-dir`` / ``--served-onset-dir`` the probabilities it runs on,
when the models under test are not today's. ``--pick same-warnings`` chooses
the cell that catches the most among those that warn no more often than
today's rule, instead of the best F1.

``--out-thresholds FILE`` writes the chosen AND cells, with a single p_post
limit per lead for the fallback and the all-clear, as a
``push_thresholds.json``. ``--single-pct`` sets that single limit by hand:
picked like the rule it only follows the number of warnings, and on
probabilities that run high it lands where the all-clear would say "no longer
expected" at an 80 % chance of rain. Under the radar truth the file names the
two models the limits belong to (``--wet-model`` / ``--onset-model``: the
files that will be installed).

The sanity gate holds the replay against the counts of the September 2026
archive the study was written on. It runs on that archive only.

Offline and read-only: parquet in, ``report.md`` / ``results.json`` out.

Usage (from ``sidecar/``)::

    PYTHONPATH=../src:. .venv/bin/python ../scripts/combined_rule_study.py \\
        --post-dir ~/dmi-nowcast-corpus-local/stations/replay_rp_trees_all_oof/decisions \\
        --onset-dir ~/dmi-nowcast-corpus-local/stations/replay_onset_trees_all_oof/decisions \\
        --corpus-dir ~/dmi-nowcast-corpus-local \\
        --out-dir ~/dmi-nowcast-corpus-local/stations/combined_rule_study --workers 8
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "sidecar", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eta_revision_study as ers  # noqa: E402
from dmi_nowcast_core.postprocess import (  # noqa: E402
    TARGET_ONSET,
    TARGET_WET,
    TRUTH_GAUGE,
    TRUTH_KINDS,
    TRUTH_RADAR,
    season_of_month,
    truth_kind,
)
from dmi_nowcast_core.push_rules import (  # noqa: E402
    DEFAULT_PERSISTENCE_OBS,
    DEFAULT_REARM_AFTER_MIN,
)
from dmi_nowcast_core.push_thresholds import (  # noqa: E402
    DEFAULT_FALLBACK_THRESHOLD_PCT,
    SCHEMA_VERSION,
    validate_thresholds,
)
from dmi_nowcast_core.radar_truth import RADAR_WET_MM_H, radar_series  # noqa: E402
from dmi_nowcast_core.warning_score import (  # noqa: E402
    DEFAULT_COVERAGE_GAP_MIN,
    DEFAULT_DRY_MIN,
    DEFAULT_MIN_KNOWN_SLOTS,
    DEFAULT_ONSET_MIN_MM,
    DEFAULT_TOLERANCE_MIN,
    check_silent_share,
    coverage_runs,
    score_warnings,
    skill_scores,
)
from dmi_nowcast_sidecar.threshold_sweep import (  # noqa: E402
    FIT_MIN_USEFUL_LEAD_MIN,
    silent_gauge_sentence,
    write_atomic,
)

LEADS = (20, 30, 45, 60)
#: The shipped thresholds on p_post (thresholds_rp_trees_all). The default of
#: ``--served``.
SERVED_PCT = {20: 35, 30: 45, 45: 60, 60: 65}
#: Joined rows of the archive the expected counts below were taken on
#: (2025-12 to 2026-09, 272 day files). The gate means nothing elsewhere.
GATE_ARCHIVE_ROWS = 4_018_648
SWEEP_EXPECTED = ers.SWEEP_EXPECTED
#: thresholds_onset_trees_all_low/sweep.md, lead 20 at 26 %.
#:
#: Review R5 (unscorable grading, 2026-09-27): ``false_alarms`` was 6638
#: in sweep.md; the same replay under R5 grading moves exactly 267 of
#: those warnings to ``unscorable`` (measured 2026-09-27: 6638 − 6371 = 267
#: = the unscorable count), so the gate now expects 6371. Hits, late and misses
#: are unchanged by construction.
ONSET_EXPECTED = {"lead": 20, "pct": 26, "hits": 3111, "false_alarms": 6371,
                  "late": 281, "misses": 8660}

ONSET_GRID = tuple(range(4, 41, 2))
A_GRID = tuple(range(10, 41, 2))
B_GRID = tuple(range(35, 86, 5))
BLEND_W = (0.25, 0.5, 0.75)
BLEND_T = tuple(range(10, 71, 2))

#: Count slots per (cell, day): hits, late, false alarms, pending, misses,
#: unscorable. Unscorable is appended LAST so the first five keep their
#: positions (``_pr`` and older five-slot arrays read them by index).
N_SLOTS = 6
BOOTSTRAP_N = 500
US_PER_DAY = 86_400_000_000


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def parse_served(text: str) -> dict[int, tuple[int, int]]:
    """``"20=35,30=22/35"`` → ``{20: (0, 35), 30: (22, 35)}``.

    One number is the single rule, ``p_post >= b``; ``a/b`` is the AND rule,
    ``p_onset >= a AND p_post >= b`` (b may be 0).
    """
    out: dict[int, tuple[int, int]] = {}
    for item in str(text or "").split(","):
        if not item.strip():
            continue
        lead, _, rule = item.partition("=")
        a, slash, b = rule.partition("/")
        a, b = (int(a), int(b)) if slash else (0, int(a))
        if not 0 <= a < 100 or not (0 if a else 1) <= b < 100:
            raise ValueError(f"not a rule in percent: {item.strip()!r}")
        out[int(lead)] = (a, b)
    return out


def parse_grid(text: str) -> tuple[int, ...]:
    """``"35:85:5"`` → 35, 40, … 85; or a comma list."""
    if ":" not in text:
        grid = tuple(int(v) for v in text.split(",") if v.strip())
    else:
        lo, hi, *step = (int(v) for v in text.split(":"))
        grid = tuple(range(lo, hi + 1, step[0] if step else 1))
    if not grid or min(grid) < 0 or max(grid) >= 100:
        raise ValueError(f"not a grid of percents: {text!r}")
    return grid


def build_cells(leads: Sequence[int], blend: bool = False, *,
                served: Mapping[int, tuple[int, int]] | None = None,
                a_grid: Sequence[int] = A_GRID, b_grid: Sequence[int] = B_GRID,
                single: bool = False, single_pct: int | None = None) -> list[tuple]:
    """Cells ``(lead, family, x, y)``; x/y are percent (blend: x = w).

    ``single`` adds the family ``post``, ``p_post >= y`` over ``b_grid``:
    where the single limit of a thresholds file comes from. ``single_pct``
    leaves that family the one given cell.
    """
    singles = [b for b in b_grid if b > 0] if single_pct is None else [single_pct]
    cells = []
    for lead in leads:
        cells.append((lead, "served", *(served or {}).get(lead, (0, SERVED_PCT.get(lead, 0)))))
        cells += [(lead, "onset", a, 0) for a in ONSET_GRID]
        cells += [(lead, "or", a, b) for a in a_grid for b in b_grid]
        cells += [(lead, "and", a, b) for a in a_grid for b in b_grid]
        if single:
            cells += [(lead, "post", 0, b) for b in singles]
        if blend:
            cells += [(lead, "blend", w, t) for w in BLEND_W for t in BLEND_T]
    return cells


def _over(p: np.ndarray, pct: float) -> np.ndarray:
    """The engine's comparison, verbatim: ``p >= threshold_pct / 100``."""
    with np.errstate(invalid="ignore"):
        return p >= pct / 100


def rule_column(p_onset: np.ndarray, p_post: np.ndarray, family: str,
                x: float, y: float) -> np.ndarray:
    """Indicator probability the engine sees at 50 %: 1 fire, 0 not, NaN skip.

    A row with a missing input the rule reads is NaN (the engine's replay
    skips it, as it skips a null probability).
    """
    if family == "served" and x > 0:
        family = "and"
    if family in ("served", "post"):
        fire, missing = _over(p_post, y), np.isnan(p_post)
    elif family == "onset":
        fire, missing = _over(p_onset, x), np.isnan(p_onset)
    else:
        missing = np.isnan(p_onset) | np.isnan(p_post)
        if family == "or":
            fire = _over(p_onset, x) | _over(p_post, y)
        elif family == "and":
            fire = _over(p_onset, x) & _over(p_post, y)
        elif family == "blend":
            fire = _over(x * p_onset + (1 - x) * p_post, y)
        else:
            raise ValueError(family)
    return np.where(missing, np.nan, fire.astype(float))


# ---------------------------------------------------------------------------
# Loading and the 1:1 join
# ---------------------------------------------------------------------------


def load_onset(onset_dir: Path, leads: Sequence[int]) -> tuple[dict, dict]:
    """Per-station ``{radar, gen, o<lead>, eta, observed}``, dedup last-file-wins."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    wanted = ["radar_ts", "generated_at", "station_id", "eta_min", "observed_mm_h"] + [
        f"p_onset_{lead}" for lead in leads]
    files = sorted(Path(onset_dir).rglob("*.parquet"))
    tables = []
    for order, path in enumerate(files):
        t = pq.read_table(path, columns=wanted)
        tables.append(t.append_column("_file", pa.array(np.full(t.num_rows, order, np.int32))))
    table = pa.concat_tables(tables)

    def ts(name):
        arr = table.column(name).cast(pa.timestamp("us", tz="UTC")).to_numpy(zero_copy_only=False)
        return arr.astype("datetime64[us]").astype(np.int64)

    def f64(name):
        return table.column(name).cast(pa.float64()).to_numpy(zero_copy_only=False)

    radar, gen = ts("radar_ts"), ts("generated_at")
    codes, stations = ers._encode(np.asarray(table.column("station_id").to_pylist(), dtype=object))
    fields = {"eta": f64("eta_min"), "observed": f64("observed_mm_h")}
    for lead in leads:
        fields[f"o{lead}"] = f64(f"p_onset_{lead}")
    order = np.lexsort((table.column("_file").to_numpy(), radar, codes))
    c_s, r_s = codes[order], radar[order]
    last = np.ones(order.size, bool)
    last[:-1] = (c_s[1:] != c_s[:-1]) | (r_s[1:] != r_s[:-1])
    counts = {"files": len(files), "rows": table.num_rows,
              "duplicates": int(order.size - last.sum())}
    order = order[last]
    out = {}
    for chunk in np.split(order, np.flatnonzero(np.diff(codes[order])) + 1):
        if chunk.size:
            a = {"radar": radar[chunk], "gen": gen[chunk]}
            a.update({k: v[chunk] for k, v in fields.items()})
            out[stations[codes[chunk[0]]]] = a
    return out, counts


def join_onset(post: dict, onset: dict, leads: Sequence[int]) -> dict:
    """Attach ``o<lead>`` to each post station's arrays; count the join.

    Matches on (station, radar_ts). Unmatched post rows get NaN (skipped by
    any rule that reads p_onset). ``generated_at`` / ETA / observed of the
    matched pairs are compared, since the rule inputs must be the same row.
    """
    j = {"post_rows": 0, "onset_rows": 0, "matched": 0, "post_only": 0,
         "onset_only": 0, "gen_mismatch": 0, "eta_mismatch": 0, "observed_mismatch": 0}
    for sid, a in post.items():
        n = a["radar"].size
        j["post_rows"] += n
        for lead in leads:
            a[f"o{lead}"] = np.full(n, np.nan)
        b = onset.get(sid)
        if b is None:
            j["post_only"] += n
            continue
        _, ia, ib = np.intersect1d(a["radar"], b["radar"], assume_unique=True, return_indices=True)
        j["matched"] += ia.size
        j["post_only"] += n - ia.size
        for lead in leads:
            a[f"o{lead}"][ia] = b[f"o{lead}"][ib]
        j["gen_mismatch"] += int((a["gen"][ia] != b["gen"][ib]).sum())
        for key, name in (("eta", "eta_mismatch"), ("observed", "observed_mismatch")):
            x, y = a[key][ia], b[key][ib]
            j[name] += int((~((x == y) | (np.isnan(x) & np.isnan(y)))).sum())
    j["onset_rows"] = sum(b["radar"].size for b in onset.values())
    j["onset_only"] = j["onset_rows"] - j["matched"]
    return j


def attach(rows: dict, other: dict, names: Mapping[str, str], log) -> None:
    """Add ``other``'s columns to ``rows`` under new names, by (station, radar_ts).

    A row ``other`` does not have gets NaN: the rule reading it is skipped
    there, as it is on a null probability.
    """
    matched = total = 0
    for sid, a in rows.items():
        total += a["radar"].size
        for name in names.values():
            a[name] = np.full(a["radar"].size, np.nan)
        b = other.get(sid)
        if b is None:
            continue
        _, ia, ib = np.intersect1d(a["radar"], b["radar"], assume_unique=True, return_indices=True)
        matched += ia.size
        for source, name in names.items():
            a[name][ia] = b[source][ib]
    log(f"today's rows: {matched} of {total} matched for {', '.join(names.values())}")


# ---------------------------------------------------------------------------
# Replay and grading, per station
# ---------------------------------------------------------------------------


def score_station(arrays, onsets, known_until, cells, day0_us, n_days,
                  gauge_known=None, truth: str = TRUTH_GAUGE) -> dict:
    """``{cell: int array (n_days, 6)}`` of hits/late/fa/pending/misses/unscorable by UTC day.

    Warnings are dated by their send instant, misses by the onset.
    ``gauge_known`` is the station's ``KnownGrid`` (``None`` = nothing is
    ever unscorable, the pre-R5 grading).

    Under the radar ``truth`` a warning is right when any start falls in its
    window, however soon, so nothing is late and two warnings may share one.
    """
    radar = truth == TRUTH_RADAR
    runs = ers.run_ids(arrays["radar"])
    radar_dt = [ers.to_dt(v) for v in arrays["radar"]]
    gen_dt = [ers.to_dt(v) for v in arrays["gen"]]
    gen, eta = arrays["gen"], arrays["eta"]
    slot = {"hit": 0, "late": 1, "false_alarm": 2, "pending": 3, "unscorable": 5}
    out = {}
    coverage_by_lead = {}
    for cell in cells:
        lead, family, x, y = cell
        p_onset, p_post = arrays[f"o{lead}"], arrays[f"p{lead}"]
        if family == "served":
            # Today's rule reads today's probabilities, when they were given.
            p_onset = arrays.get(f"so{lead}", p_onset)
            p_post = arrays.get(f"sp{lead}", p_post)
        col = rule_column(p_onset, p_post, family, x, y)
        pushes, _ = ers.replay_pushes({**arrays, f"p{lead}": col}, lead, 50,
                                      runs=runs, radar_dt=radar_dt, gen_dt=gen_dt)
        pushes.sort(key=lambda i: (gen[i], i))
        if lead not in coverage_by_lead:
            coverage_by_lead[lead] = coverage_runs(
                radar_dt, max_gap_min=DEFAULT_COVERAGE_GAP_MIN,
                extend_min=lead + DEFAULT_TOLERANCE_MIN)
        res = score_warnings(
            [(gen_dt[i], ers._opt(eta[i])) for i in pushes], list(onsets),
            lead_min=int(lead), tolerance_min=DEFAULT_TOLERANCE_MIN,
            dry_min=DEFAULT_DRY_MIN, onset_min_mm=DEFAULT_ONSET_MIN_MM,
            known_until=known_until, coverage=coverage_by_lead[lead],
            min_useful_lead_min=0.0 if radar else FIT_MIN_USEFUL_LEAD_MIN,
            gauge_known=gauge_known, shared_onsets=radar,
        )
        counts = np.zeros((n_days, N_SLOTS), np.int32)
        for i, w in zip(pushes, res.warnings):
            counts[(int(gen[i]) - day0_us) // US_PER_DAY, slot[w.outcome]] += 1
        for o in res.onsets:
            if o.outcome == "miss":
                d = (ers.to_us(o.onset_utc) - day0_us) // US_PER_DAY
                if 0 <= d < n_days:
                    counts[d, 4] += 1
        out[cell] = counts
    return out


_SHARED: dict | None = None


def _work(task):
    station, lead = task
    s = _SHARED
    cells = [c for c in s["cells"] if c[0] == lead]
    return score_station(s["arrays"][station], s["onsets"].get(station, ()),
                         s["known_until"].get(station), cells, s["day0"], s["n_days"],
                         gauge_known=s.get("known_grids", {}).get(station),
                         truth=s.get("truth", TRUTH_GAUGE))


def run_cells(shared: dict, stations, leads, workers: int, log) -> dict:
    """``{cell: (n_days, N_SLOTS)}`` summed over stations."""
    global _SHARED
    _SHARED = shared
    total = {c: np.zeros((shared["n_days"], N_SLOTS), np.int64) for c in shared["cells"]}
    tasks = [(st, lead) for lead in leads for st in stations]
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        for n, res in enumerate(pool.map(_work, tasks, chunksize=1), 1):
            for c, v in res.items():
                total[c] += v
            if n % 25 == 0:
                log(f"  {n}/{len(tasks)} station-leads done")
    _SHARED = None
    return total


# ---------------------------------------------------------------------------
# Metrics, selection, bootstrap
# ---------------------------------------------------------------------------


def metrics(c: np.ndarray) -> dict:
    """Pooled metrics from a 5- or 6-slot count vector (slot 5 = unscorable)."""
    h, late, fa, pend, miss = (int(x) for x in c[:5])
    unscorable = int(c[5]) if len(c) > 5 else 0
    sk = skill_scores(h, fa, miss, late)
    return {"warnings": h + late + fa, "hits": h, "late": late, "false_alarms": fa,
            "pending": pend, "unscorable": unscorable, "misses": miss,
            "precision": sk["precision"], "recall": sk["recall"], "f1": sk["f1"]}


def _pr(c: np.ndarray) -> tuple[float, float]:
    """Vectorised precision / recall over the last axis (NaN on empty)."""
    h, late, fa, miss = c[..., 0], c[..., 1], c[..., 2], c[..., 4]
    with np.errstate(invalid="ignore", divide="ignore"):
        return h / (h + fa), h / (h + late + miss)


def _beats(m: Mapping, served: Mapping) -> bool:
    """Better than served on both; a rule without a graded warning beats nothing."""
    return all((m[key] or 0.0) > (served[key] or 0.0) for key in ("precision", "recall"))


def _minus(m: Mapping, served: Mapping, key: str) -> str:
    a, b = m[key], served[key]
    return "–" if a is None or b is None else f"{a - b:+.3f}"


def pick_cell(train: Mapping[tuple, np.ndarray], served: np.ndarray) -> tuple:
    """Max F1 among cells beating served on both precision and recall (>=).

    ``train`` maps cell -> pooled 5-slot counts on the training months;
    ``served`` is the served rule's counts on the same months. Falls back
    to plain max F1 when no cell qualifies. Ties go to the first cell.
    """
    sp, sr = _pr(served)
    best, best_f1, best_ok = None, -1.0, False
    for cell, c in train.items():
        p, r = _pr(c)
        if not (p > 0 and r > 0):
            continue
        f1 = 2 * p * r / (p + r)
        ok = bool(p >= sp and r >= sr)
        if (ok, f1) > (best_ok, best_f1):
            best, best_f1, best_ok = cell, f1, ok
    return best, best_ok


#: ``same-warnings`` accepts this much more than today's number: a cell is a
#: step on a grid, and the last fraction of a percent is not a difference.
SAME_WARNINGS_SLACK = 1.02


def pick_same_warnings(train: Mapping[tuple, np.ndarray], served: np.ndarray) -> tuple:
    """The cell with the most hits among those warning no more often than served.

    Same shape and return as :func:`pick_cell`. When every cell warns more
    often, the one that does so least.
    """
    def warnings(c):
        return int(c[0] + c[1] + c[2])

    limit = warnings(served) * SAME_WARNINGS_SLACK
    sp, sr = _pr(served)
    within = {cell: c for cell, c in train.items() if warnings(c) <= limit}
    if within:
        best = max(within, key=lambda cell: (int(within[cell][0]), -warnings(within[cell])))
    elif train:
        best = min(train, key=lambda cell: warnings(train[cell]))
    else:
        return None, False
    p, r = _pr(train[best])
    return best, bool(p >= sp and r >= sr)


PICKERS = {"f1": pick_cell, "same-warnings": pick_same_warnings}


def lomo(daily: Mapping[tuple, np.ndarray], served_cell: tuple, family_cells: Sequence[tuple],
         day_month: np.ndarray, pick=pick_cell) -> dict:
    """Leave-one-month-out: pick on the other months, score the held-out one.

    Returns the OOF per-day counts (n_days, N_SLOTS) and the pick per month.
    """
    months = sorted(set(day_month.tolist()))
    oof = np.zeros_like(daily[served_cell])
    picks = {}
    for m in months:
        train_days = day_month != m
        train = {c: daily[c][train_days].sum(0) for c in family_cells}
        cell, ok = pick(train, daily[served_cell][train_days].sum(0))
        if cell is None:
            continue
        held = day_month == m
        oof[held] = daily[cell][held]
        picks[int(m)] = {"cell": list(cell[1:]), "beats_served_in_train": ok}
    return {"daily": oof, "picks": picks}


def bootstrap_delta(rule: np.ndarray, served: np.ndarray, n: int = BOOTSTRAP_N,
                    seed: int = 0) -> dict:
    """Paired day-block bootstrap 95 % CI on Δprecision and Δrecall."""
    rng = np.random.default_rng(seed)
    n_days = rule.shape[0]
    w = np.stack([np.bincount(rng.integers(0, n_days, n_days), minlength=n_days)
                  for _ in range(n)]).astype(float)
    pr, rr = _pr(w @ rule)
    ps, rs = _pr(w @ served)
    dp, dr = pr - ps, rr - rs
    return {"d_precision_ci": [float(np.nanpercentile(dp, 2.5)), float(np.nanpercentile(dp, 97.5))],
            "d_recall_ci": [float(np.nanpercentile(dr, 2.5)), float(np.nanpercentile(dr, 97.5))]}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _f(v, d=3):
    return "–" if v is None else f"{v:.{d}f}"


def _cell_label(family: str, x, y) -> str:
    if family == "served" and x > 0:
        family = "and"
    if family in ("served", "post"):
        return f"p_post ≥ {y}"
    if family == "onset":
        return f"p_onset ≥ {x}"
    if family == "or":
        return f"p_onset ≥ {x} OR p_post ≥ {y}"
    if family == "and":
        return f"p_onset ≥ {x} AND p_post ≥ {y}"
    return f"{x}·p_onset + {1 - x:g}·p_post ≥ {y}"


def render_markdown(r: dict) -> str:
    L = ["# Combined-rule study (p_onset × p_post)", "",
         f"Generated {r['generated_at_utc']}. Runtime {r['runtime_s']:.0f} s. "
         "Script `scripts/combined_rule_study.py`.", ""]
    j = r["join"]
    if r["settings"].get("truth") == TRUTH_RADAR:
        L += [f"Truth: the radar. A warning is right when rain of {RADAR_WET_MM_H} mm/h or more "
              "(p90 within 1 km) starts at the place after 60 dry minutes, no later than the lead "
              "plus 10 minutes after it was sent.", ""]
    served_rule = r["settings"].get("served_rule")
    if served_rule:
        L += ["Today's rule: " + "; ".join(
            f"{lead} min {_cell_label('served', *ab)}" for lead, ab in served_rule.items())
            + (", on today's own probabilities." if r["settings"].get("served_dirs") else "."), ""]
    L += ["## Join and sanity gate", "",
          f"Join on (station_id, radar_ts), each side deduped last-file-wins: post rows {j['post_rows']}, "
          f"onset rows {j['onset_rows']}, matched {j['matched']}, post-only {j['post_only']}, "
          f"onset-only {j['onset_only']}; generated_at / ETA / observed mismatches on matched rows: "
          f"{j['gen_mismatch']} / {j['eta_mismatch']} / {j['observed_mismatch']}. "
          f"Stations scored: {r['stations_scored']}; station-days: {r['station_days']}.", "",
          ]
    if r["sanity_gate"].get("applies", True):
        L += [f"**{'PASSED' if r['sanity_gate']['passed'] else 'FAILED'}** (exact match required).", "",
              "| check | expected | got |", "| --- | ---: | ---: |"]
        for g in r["sanity_gate"]["rows"]:
            L.append(f"| {g['check']} | {g['expected']} | {g['got']} |")
    else:
        L.append("Sanity gate: not run. Its counts belong to the September 2026 archive and to the "
                 "rule served then.")
    L.append("")
    unsc = r["sanity_gate"].get("unscorable")
    if unsc:
        L += ["Unscorable warnings (no claim, gauge hole in the window or its dry lead-in; "
              "out of every count above): " + ", ".join(f"{k}: {v}" for k, v in unsc.items()) + ".", ""]
    if r["settings"].get("silent_gauge_share"):
        L += [silent_gauge_sentence(r["settings"]["silent_gauge_share"],
                                    r.get("silent_gauge_months")), ""]
    if not r["sanity_gate"]["passed"]:
        return "\n".join(L + ["The gate failed; no other number is reported."]) + "\n"

    L += ["## Out-of-sample (leave-one-month-out), pooled", "",
          "Per held-out month the family's cell is chosen on the other months by "
          + ("the most hits at no more warnings than served"
             if r["settings"].get("pick") == "same-warnings" else
             "max F1 subject to precision ≥ served AND recall ≥ served on those months (else max F1)")
          + f". Δ = rule − served; 95 % CI from a paired day-block bootstrap ({BOOTSTRAP_N} resamples)."
          + ("" if served_rule else " Served thresholds were themselves fitted on the full window "
             "(in-sample), which favours served."), ""]
    for lead, e in r["leads"].items():
        L += [f"### Lead {lead} min", "",
              "| rule | warnings | hits | late | false alarms | unscorable | misses | precision | recall | F1 | warnings / station-day | Δprecision [95 % CI] | Δrecall [95 % CI] | months beating served in training |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |"]
        for fam, x in e["oof"].items():
            m = x["pooled"]
            if fam == "served":
                d = "–", "–"
                ok = "–"
            else:
                ci = x["bootstrap"]
                sv = e["oof"]["served"]["pooled"]
                d = (f"{_minus(m, sv, 'precision')} "
                     f"[{ci['d_precision_ci'][0]:+.3f}, {ci['d_precision_ci'][1]:+.3f}]",
                     f"{_minus(m, sv, 'recall')} "
                     f"[{ci['d_recall_ci'][0]:+.3f}, {ci['d_recall_ci'][1]:+.3f}]")
                ok = f"{sum(p['beats_served_in_train'] for p in x['picks'].values())}/{len(x['picks'])}"
            L.append(f"| {x['label']} | {m['warnings']} | {m['hits']} | {m['late']} | {m['false_alarms']} | "
                     f"{m.get('unscorable', 0)} | {m['misses']} | {_f(m['precision'])} | {_f(m['recall'])} | {_f(m['f1'])} | "
                     f"{_f(x['per_station_day'], 2)} | {d[0]} | {d[1]} | {ok} |")
        L.append("")
        for fam, x in e["oof"].items():
            if fam != "served":
                picks = ", ".join(f"{k}: {_cell_label(*v['cell'])}" for k, v in x["picks"].items())
                L.append(f"- {fam} picks by held-out month: {picks}")
        L.append("")

    L += ["## In-sample Pareto: cells beating served on BOTH precision and recall (full window)", "",
          "Top 5 by F1 per family and lead; the count is all such cells.", ""]
    for lead, e in r["leads"].items():
        s = e["served_in_sample"]
        L.append(f"**Lead {lead}** — served {_f(s['precision'])} / {_f(s['recall'])} (F1 {_f(s['f1'])})")
        L.append("")
        L += ["| family | cells beating served | top cells (precision / recall / F1 / warnings) |",
              "| --- | ---: | --- |"]
        for fam, cells in e["pareto"].items():
            top = "; ".join(f"{_cell_label(fam, *c['cell'])}: {_f(c['precision'])} / {_f(c['recall'])} / "
                            f"{_f(c['f1'])} / {c['warnings']}" for c in cells[:5])
            L.append(f"| {fam} | {len(cells)} | {top or '–'} |")
        L.append("")

    L += ["## Season split of the recommended family (OOF)", ""]
    for lead, e in r["leads"].items():
        fam = e["recommended"]["family"]
        L += [f"**Lead {lead}** — {fam}", "",
              "| season | served P / R | rule P / R | ΔP | ΔR | rule warnings |", "| --- | --- | --- | ---: | ---: | ---: |"]
        for season, v in e["season"].items():
            s, x = v["served"], v["rule"]
            dp = None if x["precision"] is None or s["precision"] is None else x["precision"] - s["precision"]
            dr = None if x["recall"] is None or s["recall"] is None else x["recall"] - s["recall"]
            L.append(f"| {season} | {_f(s['precision'])} / {_f(s['recall'])} | {_f(x['precision'])} / "
                     f"{_f(x['recall'])} | {_f(dp)} | {_f(dr)} | {x['warnings']} |")
        L.append("")

    L += ["## Recommendation", ""]
    for lead, e in r["leads"].items():
        rec = e["recommended"]
        L.append(f"- Lead {lead}: **{rec['family']}** — full-window cell `{rec['label']}`; "
                 f"beats served on both out of sample: {'yes' if rec['beats_both_oof'] else 'no'}"
                 f"{' (both CIs exclude 0)' if rec['both_ci_positive'] else ''}.")
    L.append("")
    if any("limits" in e for e in r["leads"].values()):
        L += ["## Limits written to the thresholds file (full window)", "",
              "| lead | rule | warnings | precision | recall | single p_post limit | warnings | precision | recall |",
              "| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |"]
        for lead, e in r["leads"].items():
            a, s = e["limits"]["and"], e["limits"]["post"]
            L.append(f"| {lead} | {_cell_label('and', *a['cell'])} | {a['warnings']} | {_f(a['precision'])} | "
                     f"{_f(a['recall'])} | {_cell_label('post', *s['cell'])} | {s['warnings']} | "
                     f"{_f(s['precision'])} | {_f(s['recall'])} |")
        L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# The thresholds file
# ---------------------------------------------------------------------------


def model_stamp(path: Path, target: str, truth: str) -> str:
    """``fitted_at_utc`` of the model at ``path``, which must be the right one."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    got = (str(doc.get("target") or TARGET_WET), truth_kind(doc.get("truth")))
    if got != (target, truth):
        raise ValueError(f"{path} is a {got[0]} model fitted on the {got[1]}, "
                         f"wanted {target} on the {truth}")
    stamp = str(doc.get("fitted_at_utc") or "")
    if not stamp:
        raise ValueError(f"{path} has no fitted_at_utc")
    return stamp


def thresholds_document(report: Mapping, *, truth: str, fallback_pct: int,
                        window: Mapping, models: Mapping | None) -> dict:
    """The chosen AND cells and single limits as a ``push_thresholds.json``.

    ``models`` is the block naming the models these limits belong to; None
    for the gauge-fitted ones, which the file format names by its absence.
    Raises when the result is not a file the service would load.
    """
    radar = truth == TRUTH_RADAR
    leads = {}
    for lead, e in report["leads"].items():
        m, single = e["limits"]["and"], e["limits"]["post"]
        h, late, fa, miss = (m[k] for k in ("hits", "late", "false_alarms", "misses"))
        a, b = m["cell"]
        leads[str(lead)] = {
            "threshold_pct": int(b), "onset_threshold_pct": int(a),
            "single_threshold_pct": int(single["cell"][1]),
            "insufficient": False,
            "f1": m["f1"], "precision": m["precision"], "recall": m["recall"],
            "far": fa / m["warnings"] if m["warnings"] else None,
            "csi": skill_scores(h, fa, miss, late)["csi"],
            "warnings": m["warnings"], "hits": h, "false_alarms": fa,
            "misses": miss, "late": late,
            "plateau": None, "radar_plateau": None, "agrees_with_radar": None,
        }
    doc = {
        "schema_version": SCHEMA_VERSION,
        "fitted_at_utc": report["generated_at_utc"],
        "objective": {
            "metric": report["settings"]["pick"],
            "min_useful_lead_min": 0.0 if radar else FIT_MIN_USEFUL_LEAD_MIN,
            # One cell is chosen, not a plateau, and no lead is held back.
            "plateau_frac": 1.0, "min_warnings": 0,
            "rearm_after_min": DEFAULT_REARM_AFTER_MIN,
            "persistence_obs": DEFAULT_PERSISTENCE_OBS,
            "tolerance_min": DEFAULT_TOLERANCE_MIN, "dry_min": DEFAULT_DRY_MIN,
            **({} if radar else {"onset_min_mm": DEFAULT_ONSET_MIN_MM}),
            "probability_column": "p_post_{lead}",
        },
        "window": dict(window),
        "fallback_threshold_pct": int(fallback_pct),
        "leads": leads,
        **({} if models is None else {"models": dict(models)}),
    }
    problems = validate_thresholds(doc)
    if problems:
        raise ValueError("the thresholds file would be refused: " + "; ".join(problems))
    return doc


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--post-dir", type=Path, required=True)
    ap.add_argument("--onset-dir", type=Path, required=True)
    ap.add_argument("--corpus-dir", type=Path, default=None,
                    help="gauge store root; required unless --truth radar")
    ap.add_argument("--truth", default=TRUTH_GAUGE, choices=list(TRUTH_KINDS),
                    help="who says whether a warning was right")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--leads", default="20,30,45,60")
    ap.add_argument("--served", default=",".join(f"{k}={v}" for k, v in SERVED_PCT.items()),
                    metavar="LEAD=B|LEAD=A/B,...",
                    help="today's rule per lead, the reference: p_post >= B, "
                         "or p_onset >= A AND p_post >= B")
    ap.add_argument("--served-post-dir", type=Path, default=None,
                    help="rows with today's p_post, when --post-dir holds "
                         "another model's")
    ap.add_argument("--served-onset-dir", type=Path, default=None,
                    help="the same for p_onset")
    ap.add_argument("--a-grid", default="10:40:2", metavar="LO:HI:STEP",
                    help="percents tried for p_onset in the combined rules")
    ap.add_argument("--b-grid", default="35:85:5", metavar="LO:HI:STEP",
                    help="percents tried for p_post in the combined rules")
    ap.add_argument("--pick", default="f1", choices=sorted(PICKERS),
                    help="how a cell is chosen: best F1 among those beating "
                         "today's rule, or the most hits at no more warnings "
                         "than today's rule")
    ap.add_argument("--out-thresholds", type=Path, default=None,
                    help="also write the chosen limits as a push_thresholds.json")
    ap.add_argument("--single-pct", type=int, default=None,
                    help="the file's single p_post limit at every lead (the "
                         "all-clear's, and the rule without p_onset), instead "
                         "of the one picked over --b-grid")
    ap.add_argument("--wet-model", type=Path, default=None,
                    help="the postprocess.json these limits belong to")
    ap.add_argument("--onset-model", type=Path, default=None,
                    help="the postprocess_push.json these limits belong to")
    ap.add_argument("--fallback-pct", type=int, default=DEFAULT_FALLBACK_THRESHOLD_PCT,
                    help="the file's percent for a lead it does not carry")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--silent-gauge-share", type=float, default=0.0,
                    help="mask a station's whole UTC month as unknown when its "
                         "wet share is below this fraction of the month's "
                         "median over the stations: a gauge that worked and "
                         "then went silent. 0.2 is the recommended value; "
                         "0 disables the rule")
    ap.add_argument("--blend", action="store_true", help="add the blend family")
    ap.add_argument("--gate-only", action="store_true", help="run only the sanity-gate cells")
    ap.add_argument("--render-only", action="store_true",
                    help="re-render report.md from results.json in --out-dir")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    from dmi_nowcast_sidecar.threshold_sweep import gauge_truth

    args = build_parser().parse_args(argv)
    try:
        check_silent_share(args.silent_gauge_share)
    except ValueError as exc:
        print(f"error: --silent-gauge-share: {exc}", file=sys.stderr)
        return 2
    started = time.time()
    out = Path(args.out_dir)
    radar_truth = args.truth == TRUTH_RADAR
    models = None
    try:
        leads = [int(x) for x in args.leads.split(",") if x.strip()]
        served = parse_served(args.served)
        a_grid, b_grid = parse_grid(args.a_grid), parse_grid(args.b_grid)
        if min(a_grid) < 1:
            raise ValueError("--a-grid starts at 1: 0 is no onset rule at all")
        if args.single_pct is not None and not 0 < args.single_pct < 100:
            raise ValueError("--single-pct is a whole percent in (0, 100)")
        if not args.render_only:
            missing = [lead for lead in leads if lead not in served]
            if missing:
                raise ValueError(f"--served has no rule for lead(s) {missing}")
            if not radar_truth and args.corpus_dir is None:
                raise ValueError("--corpus-dir is required with --truth gauge")
            if radar_truth and args.silent_gauge_share:
                raise ValueError("--silent-gauge-share: not with --truth radar")
            given = {TARGET_WET: args.wet_model, TARGET_ONSET: args.onset_model}
            stamps = {target: model_stamp(path, target, args.truth)
                      for target, path in given.items() if path is not None}
            if radar_truth and args.out_thresholds is not None:
                if len(stamps) < 2:
                    raise ValueError("--out-thresholds with --truth radar needs "
                                     "--wet-model and --onset-model")
                models = {"truth": args.truth,
                          "wet_fitted_at_utc": stamps[TARGET_WET],
                          "onset_fitted_at_utc": stamps[TARGET_ONSET]}
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.render_only:
        report = json.loads((out / "results.json").read_text(encoding="utf-8"))
        (out / "report.md").write_text(render_markdown(report), encoding="utf-8")
        return 0

    def log(msg: str) -> None:
        print(f"[{time.time() - started:7.1f}s] {msg}", file=sys.stderr, flush=True)

    post, _ = ers.load_station_arrays(args.post_dir, leads, log=log)
    onset, onset_counts = load_onset(args.onset_dir, leads)
    log(f"onset: {onset_counts}")
    join = join_onset(post, onset, leads)
    del onset
    log(f"join: {join}")
    if args.served_post_dir is not None:
        today, _ = ers.load_station_arrays(args.served_post_dir, leads, log=log)
        attach(post, today, {f"p{lead}": f"sp{lead}" for lead in leads}, log)
        del today
    if args.served_onset_dir is not None:
        today, _ = load_onset(args.served_onset_dir, leads)
        attach(post, today, {f"o{lead}": f"so{lead}" for lead in leads}, log)
        del today

    stations = sorted(post)
    lo = min(int(a["radar"].min()) for a in post.values())
    hi = max(int(a["radar"].max()) for a in post.values())
    known_grids: dict = {}
    silent_months: list = []
    if radar_truth:
        series = radar_series(
            np.concatenate([np.full(post[s]["radar"].size, s) for s in stations]),
            np.concatenate([post[s]["radar"] for s in stations]) / 1e6,
            np.concatenate([post[s]["observed"] for s in stations]))
        onsets, known_until, dead = series.onsets(), series.known_until(), []
        known_grids = series.known_grids()
        log(f"radar truth: {int(series.starts.sum())} rain start(s) at "
            f"{len(series.station_ids)} place(s)")
    else:
        onsets, known_until, _slots, dead = gauge_truth(
            Path(args.corpus_dir), stations, (ers.to_dt(lo), ers.to_dt(hi)),
            dry_min=DEFAULT_DRY_MIN, onset_min_mm=DEFAULT_ONSET_MIN_MM,
            min_known_slots=DEFAULT_MIN_KNOWN_SLOTS, log=log, known_out=known_grids,
            silent_share=float(args.silent_gauge_share), silent_out=silent_months)
    scored = [s for s in stations if s in known_until]
    day0 = lo - lo % US_PER_DAY
    n_days = int((hi + (max(60, *leads) + DEFAULT_TOLERANCE_MIN) * ers.US_PER_MIN - day0) // US_PER_DAY) + 1
    station_days = sum(np.unique((post[s]["gen"] - day0) // US_PER_DAY).size for s in scored)
    day_dt = [ers.to_dt(day0 + d * US_PER_DAY) for d in range(n_days)]
    day_month = np.array([d.year * 12 + d.month - 1 for d in day_dt])
    day_season = np.array([season_of_month(d.month) for d in day_dt])

    single = args.out_thresholds is not None
    cells = build_cells(leads, blend=args.blend, served=served,
                        a_grid=a_grid, b_grid=b_grid, single=single,
                        single_pct=args.single_pct)
    pick = PICKERS[args.pick]
    if args.gate_only:
        cells = [c for c in cells if c[1] == "served"
                 or (c[1] == "onset" and c[0] == ONSET_EXPECTED["lead"] and c[2] == ONSET_EXPECTED["pct"])]
    log(f"{len(scored)} scored stations, {len(cells)} cells, {n_days} days; {args.workers} workers")
    shared = {"arrays": post, "onsets": onsets, "known_until": known_until,
              "known_grids": known_grids, "truth": args.truth, "cells": cells, "day0": day0, "n_days": n_days}
    daily = run_cells(shared, scored, leads, int(args.workers), log)

    # --- sanity gate: exact ------------------------------------------------
    gate = []
    shipped = {lead: (0, pct) for lead, pct in SERVED_PCT.items()}
    applies = (
        not radar_truth and join["matched"] == GATE_ARCHIVE_ROWS
        and args.served_post_dir is None and args.served_onset_dir is None
        and all(served[lead] == shipped.get(lead) for lead in leads)
    )
    #: Additive (review R5): warnings the gate cells hold out as unscorable.
    gate_unscorable = {}
    for lead in leads if applies else ():
        m = metrics(daily[(lead, "served", 0, SERVED_PCT[lead])].sum(0))
        gate_unscorable[f"served {lead} min @ {SERVED_PCT[lead]} %"] = m["unscorable"]
        for key in ("warnings", "hits"):
            gate.append({"check": f"served {lead} min @ {SERVED_PCT[lead]} % {key}",
                         "expected": SWEEP_EXPECTED[lead][key], "got": m[key]})
    oc = (ONSET_EXPECTED["lead"], "onset", ONSET_EXPECTED["pct"], 0)
    if applies and oc in daily:
        m = metrics(daily[oc].sum(0))
        gate_unscorable["onset 20 min @ 26 %"] = m["unscorable"]
        for key in ("hits", "false_alarms", "late", "misses"):
            gate.append({"check": f"onset 20 min @ 26 % {key}", "expected": ONSET_EXPECTED[key],
                         "got": m[key]})
    passed = all(g["expected"] == g["got"] for g in gate)
    if applies:
        log(f"sanity gate {'PASSED' if passed else 'FAILED'}: {gate}")
        log(f"gate cells' unscorable warnings: {gate_unscorable}")
    else:
        log("sanity gate not run: not the archive and rule it was written for")

    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "join": join, "onset_load": onset_counts, "dead_gauges": list(dead),
              "stations_scored": len(scored), "station_days": int(station_days),
              "sanity_gate": {"applies": applies, "passed": passed, "rows": gate,
                              "unscorable": gate_unscorable},
              "leads": {},
              "settings": {"served_pct": {lead: served[lead][1] for lead in leads},
                           "onset_grid": ONSET_GRID, "a_grid": a_grid,
                           "b_grid": b_grid, "truth": args.truth, "pick": args.pick, "blend": bool(args.blend), "bootstrap_n": BOOTSTRAP_N}}
    if any(served[lead] != shipped.get(lead) for lead in leads):
        report["settings"]["served_rule"] = {lead: list(served[lead]) for lead in leads}
    if args.served_post_dir is not None or args.served_onset_dir is not None:
        report["settings"]["served_dirs"] = [
            None if d is None else str(d)
            for d in (args.served_post_dir, args.served_onset_dir)]
    if args.silent_gauge_share > 0:
        report["settings"]["silent_gauge_share"] = float(args.silent_gauge_share)
        report["silent_gauge_months"] = silent_months
    if passed and not args.gate_only:
        families = ["onset", "or", "and"] + (["blend"] if args.blend else [])
        for lead in leads:
            served_cell = (lead, "served", *served[lead])
            sd = daily[served_cell]
            served_m = metrics(sd.sum(0))
            e = {"served_in_sample": served_m, "oof": {}, "pareto": {}}
            e["oof"]["served"] = {"label": _cell_label("served", *served[lead]),
                                  "pooled": served_m,
                                  "per_station_day": served_m["warnings"] / station_days}
            oof_daily = {}
            for fam in families:
                fcells = [c for c in cells if c[0] == lead and c[1] == fam]
                res = lomo(daily, served_cell, fcells, day_month, pick)
                pm = metrics(res["daily"].sum(0))
                oof_daily[fam] = res["daily"]
                e["oof"][fam] = {
                    "label": f"{fam} (LOMO)", "pooled": pm,
                    "per_station_day": pm["warnings"] / station_days,
                    "bootstrap": bootstrap_delta(res["daily"], sd),
                    "picks": {f"{k // 12}-{k % 12 + 1:02d}": v for k, v in res["picks"].items()},
                }
                beat = []
                for c in fcells:
                    cm = metrics(daily[c].sum(0))
                    if _beats(cm, served_m):
                        beat.append({"cell": list(c[2:]), **cm})
                e["pareto"][fam] = sorted(beat, key=lambda c: -(c["f1"] or 0.0))
            # Recommended family: both bootstrap CIs above 0, then both OOF
            # point deltas above 0, then the highest OOF F1.
            def rank(fam):
                pm, ci = e["oof"][fam]["pooled"], e["oof"][fam]["bootstrap"]
                both = _beats(pm, served_m)
                sig = ci["d_precision_ci"][0] > 0 and ci["d_recall_ci"][0] > 0
                return (sig, both, pm["f1"] or 0.0)
            best = max(families, key=rank)
            bx = e["oof"][best]

            def on_all_days(fam):
                cell, _ = pick({c: daily[c].sum(0) for c in cells if c[0] == lead and c[1] == fam},
                               sd.sum(0))
                return cell
            full_cell = on_all_days(best)
            ci = bx["bootstrap"]
            e["recommended"] = {
                "family": best, "cell": list(full_cell[2:]), "label": _cell_label(best, *full_cell[2:]),
                "beats_both_oof": bool(rank(best)[1]),
                "both_ci_positive": bool(ci["d_precision_ci"][0] > 0 and ci["d_recall_ci"][0] > 0),
            }
            e["season"] = {
                s: {"served": metrics(sd[day_season == s].sum(0)),
                    "rule": metrics(oof_daily[best][day_season == s].sum(0))}
                for s in ("summer", "winter", "shoulder")
            }
            if single:
                e["limits"] = {}
                for fam in ("and", "post"):
                    cell = on_all_days(fam)
                    e["limits"][fam] = {"cell": list(cell[2:]), **metrics(daily[cell].sum(0))}
            report["leads"][str(lead)] = e
    report["runtime_s"] = time.time() - started
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    (out / "report.md").write_text(render_markdown(report), encoding="utf-8")
    log(f"wrote {out}/report.md and results.json")
    if single and report["leads"]:
        try:
            doc = thresholds_document(
                report, truth=args.truth, fallback_pct=args.fallback_pct, models=models,
                window={"from": ers.to_dt(lo).isoformat(), "to": ers.to_dt(hi).isoformat(),
                        "days": int(n_days), "stations": len(scored), "rows": int(join["post_rows"])})
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 3
        write_atomic(args.out_thresholds, json.dumps(doc, indent=1) + "\n")
        log(f"wrote {args.out_thresholds}")
    return 0 if passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
