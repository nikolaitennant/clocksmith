"""Compare fixed recipes without reusing the validation ranking as a test score."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import clocksmith as cs
from clocksmith.models import extensions
from clocksmith.models.classical import ClassicalModel
from clocksmith.models.numeric import NumericEstimator, numeric_state


def test_linear_is_ordinary_least_squares_including_export(tmp_path):
    # Full-rank design, nonzero intercept, and a query outside the training range.
    x = np.array([[0, 0], [1, 0], [0, 2], [1, 2], [2, 1]], dtype=float)
    y = 8 + 2 * x[:, 0] - x[:, 1]
    query = np.array([[3, 1], [0, 3]], dtype=float)
    for name in ("linear", "logistic"):
        cfg = cs.Config().with_overrides({"model.name": name, "model.task": "regression"})
        model = ClassicalModel.from_config(cfg)
        model.fit(x, y, x, y)
        np.testing.assert_allclose(model.predict(query), [13, 5])
        path = tmp_path / f"{name}.npz"
        path.write_bytes(numeric_state(model.estimator, name))
        np.testing.assert_allclose(NumericEstimator(path, name).predict(query), [13, 5])


def test_legacy_adapter_cannot_silently_turn_into_least_squares(monkeypatch):
    monkeypatch.setattr(extensions, "_FACTORIES", {})
    cs.register_model("linear", lambda **opts: None)
    study = cs.prepare(cs.datasets.synthetic(), sample="animal")
    with pytest.raises(cs.ConfigError, match="versioned name"):
        cs.plan(study, ["linear"], task="regression")
    assert cs.adapter("linear")["model.name"] == "custom"


def test_linear_and_logistic_are_never_two_ensemble_votes():
    study = cs.prepare(cs.datasets.synthetic(), sample="animal")
    assert "linear" in cs.catalog()["models"]
    with pytest.raises(cs.ConfigError, match="regression"):
        cs.plan(study, ["linear"])
    with pytest.raises(cs.ConfigError, match="ordinary least squares"):
        cs.plan(study, ["linear", "logistic"], task="regression")
    with pytest.raises(cs.ConfigError, match="regularized"):
        cs.plan(study, {"linear": {"model.options.alpha": 2}}, task="regression")
    for task in ("classification", "regression"):
        variants = cs.plan(study, "all", task=task).variants
        assert set(variants) & {"linear", "logistic"} == {"logistic"}
        weights = dict.fromkeys(variants, 1.0)
        assert cs.plan(study, "all", task=task, ensemble=weights).weights == weights


@pytest.fixture(scope="module")
def fixed(tmp_path_factory):
    root = tmp_path_factory.mktemp("fixed")
    cells = cs.datasets.synthetic()
    cells.obs["age"] = pd.factorize(cells.obs.animal)[0] + 0.25
    cells.obs["library_id"] = cells.obs.animal.astype(str) + np.where(
        np.arange(len(cells)) % 2, "-a", "-b"
    )
    cells.layers["counts"] = cells.X.copy()
    cells.X = None
    cells.write_h5ad(root / "cells.h5ad")
    study = cs.prepare(
        root / "cells.h5ad", age="age", sample="animal", layer="counts", units="months"
    ).bulk()
    fits = {}
    for name in ("linear", "ridge"):
        fits[name] = study.benchmark(
            models=[name], task="regression", folds=3, device="cpu", output=root / name
        )
    return fits


def test_compare_benchmarks_on_same_animals(fixed):
    a, b = fixed["linear"], fixed["ridge"]
    assert a.plan.folds == b.plan.folds
    assert a.predictions.animal.nunique() == len(a.predictions) == 18
    reverse = replace(b, predictions=b.predictions.iloc[::-1])
    result = cs.compare_clocks({"linear": a, "ridge": reverse}, reference="ridge")
    for name, fit in fixed.items():
        assert result.loc[name, "unit_mae"] == pytest.approx(fit.scores()["unit_mae"])
    left, right = a.predictions, b.predictions
    errors = (left.predicted - left.age).abs() - (right.predicted - right.age).abs()
    assert result.loc["linear", "delta"] == pytest.approx(errors.mean())
    assert result.loc["linear", "wins"] == (errors < 0).sum()
    assert result.loc["ridge", "samples"] == 18


def test_blend_checks_each_fold_winner_and_keeps_pooled_ids(fixed):
    a, b = fixed["linear"], fixed["ridge"]
    reverse = replace(b, predictions=b.predictions.iloc[::-1])
    mix = cs.ensemble([a, reverse], weights=[1, 3])
    expected = (a.predictions.predicted + 3 * b.predictions.predicted) / 4
    np.testing.assert_allclose(mix.predictions.predicted, expected.loc[mix.predictions.index])
    assert "clocksmith_model" not in mix.predictions
    assert a.predictions.clocksmith_model.eq("linear").all()
    assert mix.compatibility["pool_membership"]
    scores = cs.compare_clocks({**fixed, "mix": mix}, reference="ridge")
    assert scores.loc["mix", "unit_mae"] == pytest.approx(
        (expected - a.predictions.age).abs().mean()
    )
    altered = replace(b, predictions=b.predictions.assign(clocksmith_model="linear"))
    with pytest.raises(cs.DataError, match="selected recipes"):
        cs.ensemble([a, altered])


@pytest.mark.parametrize("column", ["animal", "age", "clocksmith_fold", "rows"])
def test_matching_edits_still_disagree_with_the_plan(fixed, column):
    altered = {}
    for name, fit in fixed.items():
        data = fit.predictions.copy()
        if column == "rows":
            data = data.iloc[1:]
        else:
            data[column] = np.roll(data[column].to_numpy(), 1)
        altered[name] = replace(fit, predictions=data)
    with pytest.raises(cs.DataError, match=r"[Hh]eld-out"):
        cs.compare_clocks(altered, reference="ridge")
    with pytest.raises(cs.DataError, match=r"[Hh]eld-out"):
        cs.ensemble(list(altered.values()))


def test_matching_bulk_counts_do_not_prove_cell_membership(fixed):
    fit = fixed["ridge"]
    study = fit.plan.study
    other = study.parent.cells.copy()
    other.obs_names = "other-" + other.obs_names
    changed = replace(study, parent=replace(study.parent, cells=other))
    second = replace(fit, plan=replace(fit.plan, study=changed))
    with pytest.raises(cs.DataError, match="original cells"):
        cs.compare_clocks({"a": fit, "b": second}, reference="a")
    with pytest.raises(cs.DataError, match="original cells"):
        cs.ensemble([fit, second])


def test_pooling_points_to_the_conflicting_column():
    cells = cs.datasets.synthetic()
    cells.obs["batch"] = np.where(np.arange(len(cells)) % 2, "A", "B")
    study = cs.prepare(cells, age="age", sample="animal", batch="batch")
    with pytest.raises(cs.DataError, match=r"animal.*batch"):
        study.bulk()


def test_compare_rejects_predictions_from_another_model(fixed):
    mixed = replace(fixed["linear"], predictions=fixed["ridge"].predictions)
    with pytest.raises(cs.DataError, match="selected recipes"):
        cs.compare_clocks({"linear": mixed, "ridge": fixed["ridge"]}, reference="ridge")


def test_classification_keeps_probabilities_and_pooled_identity(tmp_path):
    cells = cs.datasets.synthetic()
    cells.obs["type"] = np.where(np.arange(len(cells)) % 2, "A", "B")
    study = cs.prepare(cells, sample="animal", units="months", cell_type="type")
    pooled = study.bulk(by_cell_type=True)
    fit = pooled.benchmark(models=["ridge", "logistic"], folds=3, output=tmp_path)
    pair = {"a": fit, "b": fit}
    scores = cs.compare_clocks(pair, reference="a")
    assert scores.loc["a", "unit_accuracy"] == fit.scores()["unit_accuracy"]
    assert "selection" in scores.loc["a", "provenance"]
    assert "selection process" in (tmp_path / "index.html").read_text(encoding="utf8")
    dropped = fit.predictions.drop(columns=fit.predictions.filter(like="probability_").columns)
    wrong_task = replace(fit, predictions=dropped)
    with pytest.raises(cs.DataError, match="probabilities"):
        cs.compare_clocks({"a": wrong_task, "b": wrong_task}, reference="a")

    other = pooled.cells.copy()
    other.obs["type"] = other.obs["type"].replace("B", "C")
    changed = replace(
        fit,
        plan=replace(fit.plan, study=replace(pooled, cells=other)),
        predictions=fit.predictions.assign(type=other.obs["type"]),
    )
    with pytest.raises(cs.DataError, match="type"):
        cs.compare_clocks({"a": fit, "b": changed}, reference="a")
