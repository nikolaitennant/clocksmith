import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

import clocksmith
from clocksmith import interpret

pytest.importorskip("shap")

FAST = {"evaluation.shap_cells": 40, "evaluation.shap_background": 30}


@pytest.fixture
def ready(project):
    clocksmith.create_holdout(project)
    return project.with_overrides(FAST)


def signal_genes(age_index):
    """The synthetic data raise genes [10k, 10k+10) for the k-th age."""
    return {
        f"lnc_{i}" if i % 6 == 0 else f"gene_{i}"
        for i in range(age_index * 10, age_index * 10 + 10)
    }


@pytest.mark.parametrize("model", ["cnn", "mlp", "gated_mlp", "logistic", "random_forest"])
def test_attributions_find_the_planted_genes(ready, model):
    config = ready.with_overrides({"model.name": model, "random_forest": {"n_estimators": 30}})
    run_dir = clocksmith.train(config, name=model).run_dir

    importance = interpret.explain(run_dir)

    assert list(importance.columns) == ["5", "30", "50", "70"]
    assert len(importance) == 60
    planted = set().union(*(signal_genes(k) for k in range(4)))
    assert len(planted & set(importance.index[:40])) >= 36

    saved = np.load(run_dir / "shap_values.npz")
    assert saved["values"].shape == (40, 60, 4)
    assert list(saved["genes"]) == list(clocksmith.load_run(run_dir)[1].genes)
    split = json.loads((clocksmith.data.io.dataset_dir(ready) / "split.json").read_text())
    assert set(saved["cells"]) <= set(split["held_out"])
    assert len(set(saved["background"])) == FAST["evaluation.shap_background"]
    assert set(saved["background"]).isdisjoint(split["held_out"])


def test_gene_names_follow_a_shuffled_gene_order(ready):
    """Attribution rows must be labelled in model order, not file order."""
    config = ready.with_overrides({"genes.shuffle": True, "model.name": "mlp"})
    run_dir = clocksmith.train(config, name="shuffled").run_dir

    importance = interpret.explain(run_dir)

    for k, age in enumerate(("5", "30", "50", "70")):
        top = set(importance[age].sort_values(ascending=False).index[:10])
        assert len(top & signal_genes(k)) >= 8


def test_enabling_shap_in_the_config_runs_it_during_evaluation(ready):
    config = ready.with_overrides({"evaluation.shap": True, "model.name": "mlp"})
    run_dir = clocksmith.train(config, name="run").run_dir

    table = pd.read_csv(run_dir / "gene_importance.csv", index_col="gene")
    assert table.shape == (60, 4)
    assert (run_dir / "plots" / "gene_importance.png").exists()


def test_regression_has_one_output_named_after_the_target(ready):
    config = ready.with_overrides({"model.task": "regression", "model.name": "mlp"})
    run_dir = clocksmith.train(config, name="run").run_dir
    assert list(interpret.explain(run_dir).columns) == ["age"]


def test_shap_values_are_reused_until_something_changes(ready, monkeypatch):
    run_dir = clocksmith.train(ready.with_overrides({"model.name": "logistic"}), name="lr").run_dir
    first = interpret.explain(run_dir)

    def recompute(*args, **kwargs):
        raise AssertionError("SHAP values were computed again")

    original = interpret._shap_values
    monkeypatch.setattr(interpret, "_shap_values", recompute)
    pd.testing.assert_frame_equal(interpret.explain(run_dir), first)

    monkeypatch.setattr(interpret, "_shap_values", original)
    stored = yaml.safe_load((run_dir / "config.yaml").read_text())
    stored["evaluation"]["shap_cells"] = 20
    (run_dir / "config.yaml").write_text(yaml.safe_dump(stored))
    assert np.load(run_dir / "shap_values.npz")["values"].shape[0] == 40
    interpret.explain(run_dir)
    assert np.load(run_dir / "shap_values.npz")["values"].shape[0] == 20


def test_float32_attributions_keep_their_mean_after_reload(ready, monkeypatch):
    config = ready.with_overrides({"model.name": "ridge", "evaluation.plots": False})
    run_dir = clocksmith.train(config, name="ridge").run_dir
    values = np.zeros((40, 60, 4), dtype=np.float32)
    values[0, 0, 0] = 1
    values[1:, 0, 0] = -(2.0**-26)
    values[:, 1, 0] = 0.00012345678
    monkeypatch.setattr(interpret, "_shap_values", lambda *args: values)

    first = interpret.explain(run_dir)
    assert first.loc["gene_1", "5"] == float(values[0, 1, 0])
    assert first.loc["lnc_0", "5"] == (1 + 39 * 2.0**-26) / 40
    pd.testing.assert_frame_equal(interpret.explain(run_dir), first, check_exact=True)


def test_replaced_importance_table_is_not_reused(ready):
    run_dir = clocksmith.train(ready.with_overrides({"model.name": "ridge"}), name="lr").run_dir
    original = interpret.explain(run_dir)
    replaced = original.copy()
    replaced.iloc[0, 0] += 9999
    replaced.to_csv(run_dir / "gene_importance.csv")

    pd.testing.assert_frame_equal(interpret.explain(run_dir), original)
    restored = pd.read_csv(run_dir / "gene_importance.csv", index_col="gene")
    pd.testing.assert_frame_equal(restored, original)


def test_each_class_gets_a_shap_summary_plot(ready):
    run_dir = clocksmith.train(ready.with_overrides({"model.name": "mlp"}), name="mlp").run_dir
    interpret.explain(run_dir)
    for age in ("5", "30", "50", "70"):
        assert (run_dir / "plots" / f"shap_{age}.png").stat().st_size > 0


@pytest.mark.parametrize("model", ["ridge", "elastic_net", "lasso"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_regularized_linear_shap_values_sum_to_the_margin(ready, model, task):
    from clocksmith.models.classical import ClassicalModel

    config = ready.with_overrides({"model.name": model, "model.task": task})
    learner = ClassicalModel.from_config(config)
    x = np.random.default_rng(42).normal(size=(60, 10))
    y = np.tile([0, 1, 2], 20) if task == "classification" else 3 * x[:, 0]
    learner.fit(x[:48], y[:48], x[48:54], y[48:54])
    est = learner.estimator
    margin = est.decision_function if task == "classification" else est.predict
    values = interpret._shap_values(learner, x[:18], x[54:], 42)
    expected = margin(x[54:]) - margin(x[:18]).mean(axis=0)
    np.testing.assert_allclose(values.sum(axis=1), expected.reshape(6, -1), atol=1e-6)


def test_ordinal_explanations_are_named_by_threshold(ready):
    config = ready.with_overrides({"model.name": "ordinal", "evaluation.plots": False})
    run_dir = clocksmith.train(config, name="thresholds").run_dir
    importance = interpret.explain(run_dir)
    assert list(importance.columns) == ["above_5", "above_30", "above_50"]
    with np.load(run_dir / "shap_values.npz") as saved:
        assert list(saved["outputs"]) == list(importance.columns)
        assert saved["values"].shape == (40, 60, 3)
        assert np.isfinite(saved["values"]).all()


def test_cached_explanations_keep_fly_symbols_and_check_input(adata, tmp_path):
    adata.var_names = ["nan", "NA", "0001", *adata.var_names[3:]]
    run = clocksmith.train(
        adata,
        model="ridge",
        dataset="fly",
        output=tmp_path,
        device="cpu",
        settings={**FAST, "evaluation.plots": False, "holdout.n_cells": 100},
    )
    expected = interpret.explain(run.run_dir, adata)
    assert {"nan", "NA", "0001"} <= set(expected.index)
    pd.testing.assert_frame_equal(interpret.explain(run.run_dir, adata), expected)
    with pytest.raises(clocksmith.DataError, match="pass the cells"):
        interpret.explain(run.run_dir)
    adata.X.data[0] += 1
    with pytest.raises(clocksmith.DataError, match="data or split changed"):
        interpret.explain(run.run_dir, adata)


def test_shared_explanations_exclude_every_validation_split(ready):
    settings = {"model.name": "ridge", "evaluation.plots": False}
    runs = {
        str(seed): clocksmith.train(
            ready.with_overrides({**settings, "seed": seed}), name=f"fit-{seed}"
        ).run_dir
        for seed in [42, 11]
    }
    panel = clocksmith.explain_replicates(runs, strata=["age"], per_group=2, seed=1234)
    assert len(panel.background) == len(panel.cells) == 8
    assert not set(panel.background) & set(panel.cells)
    dataset, held = clocksmith.pipeline.load_cells(ready)
    assert set(panel.cells) <= set(dataset.obs_names[held])
    for k, path in runs.items():
        cfg = clocksmith.pipeline.load_run_config(path)
        train = interpret.filter_cells(dataset, cfg, "train", held)
        train_rows, _ = interpret.training_rows(train, cfg)
        assert set(panel.background) <= set(train.obs_names[train_rows])
        assert panel.importance[k].shape == (60, 4)
        assert not (path / "shap_values.npz").exists()
    assert len(clocksmith.ranking_stability(panel.importance, top=5)) == 60
    repeat = clocksmith.explain_replicates(
        dict(reversed(list(runs.items()))), strata=["age"], per_group=2, seed=1234
    )
    assert panel.background == repeat.background
    assert panel.cells == repeat.cells
    pd.testing.assert_frame_equal(panel.importance["42"], repeat.importance["42"])
    with pytest.raises(clocksmith.DataError, match="Insufficient"):
        clocksmith.explain_replicates(runs, strata=["age"], per_group=1000)
    with pytest.raises(clocksmith.DataError, match="eligible"):
        clocksmith.explain_replicates(runs, include={"sex": ["unknown"]})
    with pytest.raises(clocksmith.DataError, match="distinct"):
        clocksmith.explain_replicates({"a": runs["42"], "b": runs["42"]})


@pytest.mark.parametrize("model", ["logistic", "ordinal"])
def test_linear_margins_use_entire_declared_background(ready, model):
    from clocksmith.models.classical import ClassicalModel

    config = ready.with_overrides({"model.name": model})
    learner = ClassicalModel.from_config(config)
    rng = np.random.default_rng(101)
    x = rng.normal(size=(150, 4))
    y = np.digitize(x[:, 0] - x[:, 1], [-0.5, 0.5])
    learner.fit(x[:137], y[:137], x[137:142], y[137:142])

    values = interpret._shap_values(learner, x[:137], x[142:], 42)
    est = learner.estimator
    coef = np.vstack([m.coef_ for m in est.models]) if model == "ordinal" else est.coef_
    expected = (x[142:] - x[:137].mean(axis=0))[:, :, None] * coef.T
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-6)


def test_xgboost_vector_base_score_has_an_actionable_error(monkeypatch):
    import shap

    model = SimpleNamespace(name="xgboost", estimator=object())
    x = np.ones((3, 2))

    def old_reader(*args, **kwargs):
        float("[0.1,0.9]")

    monkeypatch.setattr(shap, "TreeExplainer", old_reader)
    with pytest.raises(clocksmith.ClocksmithError, match=r"shap>=0\.50"):
        interpret._shap_values(model, x, x, 42)
    with pytest.raises(ValueError, match="could not convert"):
        interpret._shap_values(SimpleNamespace(name="random_forest", estimator=object()), x, x, 42)

    def unrelated(*args, **kwargs):
        raise ValueError("missing features")

    monkeypatch.setattr(shap, "TreeExplainer", unrelated)
    with pytest.raises(ValueError, match="missing features"):
        interpret._shap_values(model, x, x, 42)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_tree_shap_uses_declared_background(ready, task):
    from clocksmith.models.classical import ClassicalModel

    config = ready.with_overrides(
        {"model.name": "random_forest", "model.task": task, "random_forest.n_estimators": 5}
    )
    learner = ClassicalModel.from_config(config)
    x = np.random.default_rng(203).normal(size=(160, 2))
    y = (x[:, 0] > x[:, 1]).astype(int)
    learner.fit(x[:137], y[:137], x[137:145], y[137:145])
    est = learner.estimator
    predict = est.predict_proba if task == "classification" else est.predict
    rows = x[145:150]

    # With two genes the exact Shapley value averages two possible reveal orders.
    for reference in (x[:137] - 1, x[:137] + 1):
        baseline = predict(reference).mean(axis=0)
        expected = []
        for row, output in zip(rows, predict(rows), strict=True):
            a = predict(np.where([True, False], row, reference)).mean(axis=0)
            b = predict(np.where([False, True], row, reference)).mean(axis=0)
            expected.append([(a - baseline + output - b) / 2, (b - baseline + output - a) / 2])
        values = interpret._shap_values(learner, reference, rows, 42)
        np.testing.assert_allclose(
            values, np.asarray(expected).reshape(len(rows), 2, -1), rtol=0, atol=1e-6
        )
