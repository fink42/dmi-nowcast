"""A model fitted without some feature families must be servable.

The families used to be taken out of the fitted matrix but not out of the
stored design, so the document loaded, rebuilt the full width and failed on
every row. The design now says what was left out, and
``serving_problem`` catches any document whose design and model disagree.
"""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from dmi_nowcast_core import postprocess as pp
from dmi_nowcast_core.radar_truth import truth_header

LEADS = (20, 45)
DESIGN_LEADS = (10, 20, 30, 45, 60)
NO_GAUGES = ("gauge", "neighbour")


@pytest.fixture(scope="module")
def data() -> tuple[dict, dict]:
    rng = np.random.default_rng(11)
    n = 1500
    t = 1_772_000_000 + np.arange(n) * 3600
    signal = rng.uniform(size=n)
    rows: dict = {
        "season": pp.seasons_from_epoch(t),
        "hour_utc": pp.hours_from_epoch(t).astype(np.float64),
    }
    for name in pp.DESIGN_SOURCE_COLUMNS:
        if name != "hour_utc":
            values = np.abs(rng.normal(signal, 0.5))
            rows[name] = np.where(rng.random(n) < 0.05, np.nan, values)
    for lead in DESIGN_LEADS:
        rows[pp.raw_fraction_column(lead)] = np.clip(
            signal + rng.normal(0, 0.1, n), 0, 1,
        )
        for name in (f"ens_mean_{lead}", f"ens_p90_{lead}"):
            rows[name] = signal * lead
    truth = {
        lead: (
            (rng.uniform(size=n) < signal * lead / 60).astype(float),
            np.ones(n, dtype=bool),
        )
        for lead in LEADS
    }
    return rows, truth


def _fit(data, kind=pp.KIND_LOGISTIC, design=pp.DESIGN_V2, drop=NO_GAUGES, **kw):
    rows, truth = data
    tree_params = {"n_estimators": 20, "num_leaves": 8, "num_threads": 2} if "trees" in kind else None
    return pp.fit_postprocess(
        rows, truth, LEADS, design_leads=DESIGN_LEADS,
        settings=pp.FitSettings(
            kind=kind, design=design, drop_families=drop, tree_params=tree_params,
        ),
        **kw,
    )


def _round_trips(model, rows) -> pp.PostprocessModel:
    again = pp.PostprocessModel.loads(model.dumps())
    assert pp.serving_problem(again) is None
    assert pp.design_columns(again.design_leads, again.spec) == again.feature_names
    want, got = model.predict(rows), again.predict(rows)
    for lead in LEADS:
        np.testing.assert_array_equal(got[lead], want[lead])
        assert np.isfinite(got[lead]).all() and np.ptp(got[lead]) > 0
    return again


@pytest.mark.parametrize("kind", ["trees", "trees-shared"])
def test_a_tree_model_without_gauges_predicts_after_a_round_trip(
    data, kind: str,
) -> None:
    pytest.importorskip("lightgbm")
    model = _fit(data, kind=kind)
    assert not any(
        name.startswith(("g_", "ng_", "log1p_g_", "log1p_ng_"))
        for name in model.feature_names
    )
    again = _round_trips(model, data[0])
    assert again.spec.drop_families == NO_GAUGES
    # The document of the old bug: the full design beside the narrow model.
    raw = json.loads(model.dumps())
    raw["design"] = pp.design_spec(
        data[0], DESIGN_LEADS, version=pp.DESIGN_V2,
        shared_lead=kind == "trees-shared",
    ).to_json()
    broken = pp.PostprocessModel.from_json(raw)
    assert "was fitted on" in pp.serving_problem(broken)


@pytest.mark.parametrize("kind", ["logistic", "logistic-shared"])
@pytest.mark.parametrize("design", ["v1", "v2"])
@pytest.mark.parametrize("drop", [
    NO_GAUGES, ("up",), ("raw_frac", "time"), ("ensemble", "motion", "eta"),
])
def test_every_kind_and_family_round_trips(data, kind, design, drop) -> None:
    model = _fit(data, kind=kind, design=design, drop=drop)
    for family in drop:
        assert not pp.family_columns(model.feature_names, family).any()
    _round_trips(model, data[0])


@pytest.mark.parametrize("design", ["v1", "v2"])
def test_the_design_is_the_full_one_without_the_families(data, design) -> None:
    rows = data[0]
    full = pp.design_spec(rows, DESIGN_LEADS, version=design)
    names = pp.design_columns(DESIGN_LEADS, full)
    matrix = pp.build_design(rows, DESIGN_LEADS, full)
    for drop in (NO_GAUGES, ("up",), ("raw_frac", "obs"), ("time",)):
        keep = ~np.logical_or.reduce(
            [pp.family_columns(names, family) for family in drop],
        )
        spec = pp.design_spec(
            rows, DESIGN_LEADS, version=design, drop_families=drop,
        )
        assert pp.design_columns(DESIGN_LEADS, spec) == tuple(
            name for name, ok in zip(names, keep) if ok
        )
        np.testing.assert_array_equal(
            pp.build_design(rows, DESIGN_LEADS, spec), matrix[:, keep],
        )


def test_the_dropped_columns_need_not_be_there(data) -> None:
    rows, truth = data
    lean = {
        name: values for name, values in rows.items()
        if not name.startswith(("g_", "ng_"))
    }
    assert len(lean) < len(rows)
    model = _fit(data)
    same = _fit((lean, truth))
    assert same.feature_names == model.feature_names
    np.testing.assert_array_equal(
        same.predict(lean)[20], model.predict(rows)[20],
    )


def test_a_default_design_document_is_unchanged(data) -> None:
    model = _fit(data, drop=())
    assert "drop_families" not in json.loads(model.dumps())["design"]
    assert pp.serving_problem(model) is None


def test_serving_problem_names_the_fault(data) -> None:
    model = _fit(data)
    swapped = dataclasses.replace(
        model, feature_names=model.feature_names[::-1],
    )
    assert "column(s)" in pp.serving_problem(swapped)
    blind = dataclasses.replace(model, models={
        lead: dataclasses.replace(m, intercept=float("nan"))
        for lead, m in model.models.items()
    })
    assert pp.serving_problem(blind) is not None


def test_the_truth_header_is_additive(data) -> None:
    gauge = _fit(data)
    assert "truth" not in json.loads(gauge.dumps())
    assert gauge.truth_kind == pp.TRUTH_GAUGE
    radar = _fit(data, truth_block=truth_header())
    doc = json.loads(radar.dumps())
    assert doc["truth"] == truth_header()
    assert doc["schema_version"] == pp.SCHEMA_VERSION
    assert doc["target"] == pp.TARGET_WET
    again = pp.PostprocessModel.loads(radar.dumps())
    assert again.truth_kind == pp.TRUTH_RADAR and again.truth == truth_header()
