"""End-to-end runs on a small synthetic project: train, save, reload, score."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import clocksmith
from clocksmith import pipeline
from clocksmith.data import io
from clocksmith.data.holdout import held_out_mask
from clocksmith.errors import DataError
from tests.conftest import make_adata

# xgboost is exercised in tests/test_xgboost.py, in a process of its own.
MODELS = ["cnn", "mlp", "gated_mlp", "logistic", "random_forest"]
FAST = {"random_forest": {"n_estimators": 20}}


def split(config):
    """The dataset, and which of its cells are held out."""
    cells = io.load(config)
    return cells, held_out_mask(config, cells)


@pytest.fixture
def ready(project):
    """A project whose holdout has been created."""
    clocksmith.create_holdout(project)
    return project.with_overrides(FAST)


@pytest.mark.parametrize("model", MODELS)
def test_every_model_learns_the_planted_signal(ready, model):
    result = clocksmith.train(ready.with_overrides({"model.name": model}), name=model)

    assert result.validation["accuracy"] > 0.9
    assert result.evaluation["accuracy"] > 0.9
    assert result.evaluation["auc"] > 0.95
    cells, is_held_out = split(ready)
    held_out = cells[is_held_out].obs
    assert result.evaluation["n_cells"] == len(held_out)
    majority = result.evaluation["baselines"]["majority_class"]
    assert majority["accuracy"] < 0.4


@pytest.mark.parametrize("model", MODELS)
def test_regression(ready, model):
    config = ready.with_overrides(
        {"model.name": model, "model.task": "regression", "training.epochs": 40}
    )
    result = clocksmith.train(config, name=model)

    assert result.evaluation["r2"] > 0.8
    assert result.evaluation["baselines"]["mean"]["r2"] <= 0.01
    assert (result.run_dir / "plots" / "predicted_vs_true.png").exists()


@pytest.mark.parametrize("model", MODELS)
def test_a_reloaded_run_reproduces_its_evaluation(ready, model):
    result = clocksmith.train(ready.with_overrides({"model.name": model}), name=model)
    first = pd.read_csv(result.run_dir / "predictions.csv", index_col=0)

    # On the device it was trained on: another device changes the last digits.
    again = clocksmith.evaluate(result.run_dir, device=ready.device)
    second = pd.read_csv(result.run_dir / "predictions.csv", index_col=0)

    assert again["accuracy"] == result.evaluation["accuracy"]
    pd.testing.assert_frame_equal(first, second)


def test_run_directory_is_self_describing(ready):
    result = clocksmith.train(ready, name="run")
    run_dir = result.run_dir

    for name in (
        "config.yaml",
        "run.json",
        "preprocessor.json",
        "model.pt",
        "history.json",
        "metrics.json",
        "predictions.csv",
        "plots/training_curves.png",
        "plots/confusion_matrix.png",
        "plots/roc_curves.png",
    ):
        assert (run_dir / name).exists(), name

    assert (
        clocksmith.Config.from_dict(yaml.safe_load((run_dir / "config.yaml").read_text())) == ready
    )
    record = json.loads((run_dir / "run.json").read_text())
    cells, is_held_out = split(ready)
    training_file = cells[~is_held_out].obs
    assert record["n_train_cells"] + record["n_validation_cells"] == len(training_file)
    assert sum(record["train_targets"]["class_counts"]) == record["n_train_cells"]
    history = json.loads((run_dir / "history.json").read_text())
    assert history["val_loss"][record["best_epoch"] - 1] == min(history["val_loss"])


def test_predictions_line_up_with_cell_metadata(ready):
    """Each row's metadata must belong to the cell that row's prediction is for."""
    run_dir = clocksmith.train(ready, name="run").run_dir
    table = pd.read_csv(
        run_dir / "predictions.csv", index_col=0, dtype={"age": str, "predicted": str}
    )
    cells, is_held_out = split(ready)
    held_out = cells[is_held_out]

    assert "mix" in set(table["sex"])
    assert table.index.equals(held_out.obs_names)
    assert table["age"].equals(held_out.obs.loc[table.index, "age"].astype(str))
    probabilities = table.filter(like="probability_")
    assert list(probabilities.columns) == [f"probability_{age}" for age in ("5", "30", "50", "70")]
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert (table["predicted"] == table["age"]).mean() == pytest.approx(
        json.loads((run_dir / "metrics.json").read_text())["accuracy"]
    )


def test_evaluation_uses_the_settings_the_model_was_trained_with(ready):
    """Shuffled genes and scaling are stored with the run, not re-derived."""
    config = ready.with_overrides({"genes.shuffle": True, "normalize": True, "data.max_genes": 40})
    result = clocksmith.train(config, name="shuffled")

    _, preprocessor, _ = clocksmith.load_run(result.run_dir)
    assert len(preprocessor.genes) == 40
    assert list(preprocessor.genes) != sorted(preprocessor.genes)
    assert preprocessor.mean is not None
    again = clocksmith.evaluate(result.run_dir, device=ready.device)
    assert again["accuracy"] == result.evaluation["accuracy"]


def test_same_seed_same_result(ready):
    a = clocksmith.train(ready, name="a").evaluation
    b = clocksmith.train(ready, name="b").evaluation
    assert a["confusion_matrix"] == b["confusion_matrix"]
    c = clocksmith.train(ready.with_overrides({"seed": 1}), name="c")
    assert json.loads((c.run_dir / "history.json").read_text()) != json.loads(
        (c.run_dir.parent / "a" / "history.json").read_text()
    )


def test_column_split_trains_and_evaluates_on_different_groups(ready):
    split = {
        "method": "column",
        "column": "genotype",
        "train": ["control"],
        "test": ["ab42"],
    }
    result = clocksmith.train(ready.with_overrides({"data.split": split}), name="split")

    table = pd.read_csv(result.run_dir / "predictions.csv", index_col=0)
    assert set(table["genotype"]) == {"ab42"}
    assert result.evaluation["accuracy"] > 0.9


def test_binary_auc_is_oriented_correctly(ready):
    """Ages 5 and 30 sort differently as strings and as numbers."""
    cells = io.load(ready)
    path = Path(ready.data.file).with_name("binary.h5ad")
    cells[cells.obs["age"].isin(["5", "30"])].write_h5ad(path)

    result = clocksmith.train(ready.with_overrides({"data.file": str(path)}), name="binary")
    assert result.evaluation["accuracy"] > 0.9
    assert result.evaluation["auc"] > 0.95


def test_predict_scores_unlabelled_cells(ready):
    run_dir = clocksmith.train(ready, name="run").run_dir
    cells = make_adata(50, seed=9)
    truth = cells.obs.pop("age")

    table = clocksmith.predict(run_dir, cells)

    assert len(table) == 50
    assert (table["predicted"] == truth.astype(str)).mean() > 0.9


def test_find_run_returns_the_latest_or_the_named(ready):
    first = clocksmith.train(ready, name="first", evaluate_after=False).run_dir
    second = clocksmith.train(ready, name="second", evaluate_after=False).run_dir
    record = json.loads((first / "run.json").read_text())
    record["created"] = "2000-01-01T00:00:00+00:00"
    (first / "run.json").write_text(json.dumps(record))

    assert clocksmith.find_run(ready) == second
    assert clocksmith.find_run(ready, "first") == first
    assert clocksmith.find_run(ready, first) == first
    with pytest.raises(DataError, match="No run found"):
        clocksmith.find_run(ready, "missing")


def test_training_twice_under_one_name_is_refused(ready):
    clocksmith.train(ready, name="run", evaluate_after=False)
    with pytest.raises(DataError, match="already exists"):
        clocksmith.train(ready, name="run")


def test_no_trained_runs_is_reported(ready):
    with pytest.raises(DataError, match="clocksmith train"):
        pipeline.find_run(ready)


def test_a_run_can_be_evaluated_from_another_directory(project, tmp_path, monkeypatch):
    """The stored config must not depend on where training was started."""
    monkeypatch.chdir(tmp_path)
    io.load(project).write_h5ad(tmp_path / "cells.h5ad")
    relative = project.with_overrides({"data.file": "cells.h5ad", "output.root": "results"})
    result = clocksmith.train(relative, name="run")
    run_dir = result.run_dir.absolute()

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    again = clocksmith.evaluate(run_dir, device=relative.device)
    assert again["accuracy"] == result.evaluation["accuracy"]


def test_a_run_trained_on_a_gpu_loads_without_one(ready):
    run_dir = clocksmith.train(ready, name="run").run_dir
    stored = yaml.safe_load((run_dir / "config.yaml").read_text())
    stored["device"] = "cuda"
    (run_dir / "config.yaml").write_text(yaml.safe_dump(stored))

    assert clocksmith.evaluate(run_dir)["accuracy"] > 0.9


def test_a_failed_run_leaves_nothing_behind(project):
    with pytest.raises(DataError, match="nope"):
        clocksmith.train(project.with_overrides({"data.target": "nope"}), name="run")
    assert not (io.dataset_dir(project) / "run").exists()

    assert clocksmith.train(project, name="run", evaluate_after=False).run_dir.name == "run"


def test_default_run_names_do_not_collide(ready):
    first = clocksmith.train(ready, evaluate_after=False).run_dir
    second = clocksmith.train(ready, evaluate_after=False).run_dir
    assert first != second
    assert first.name.startswith("age-all-cells-cnn-")


def test_metrics_file_is_strict_json(ready):
    config = ready.with_overrides({"model.task": "regression", "model.name": "logistic"})
    run_dir = clocksmith.train(config, name="run").run_dir
    json.loads((run_dir / "metrics.json").read_text(), parse_constant=pytest.fail)


def test_logistic_regularization_is_inverse_strength():
    from clocksmith.models.extensions import logistic_regression

    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    model = logistic_regression(C=4.0, solver="lbfgs", tol=1e-10).fit(x, y)
    # At the optimum, the loss gradient cancels the L2 penalty gradient.
    gradient = x.T @ (model.predict_proba(x)[:, 1] - y)
    np.testing.assert_allclose(gradient + model.coef_[0] / 4.0, 0.0, atol=1e-6)
    if "alpha" in model.get_params():
        with pytest.raises(clocksmith.ConfigError, match="either C or alpha"):
            logistic_regression(C=4.0, alpha=0.25)


def test_invalid_estimator_settings_are_config_errors(ready):
    from clocksmith.errors import ConfigError

    with pytest.raises(ConfigError, match="random_forest"):
        clocksmith.train(
            ready.with_overrides({"model.name": "random_forest", "random_forest": {"n_trees": 5}})
        )
    with pytest.raises(ConfigError, match="logistic"):
        clocksmith.train(ready.with_overrides({"model.name": "logistic", "logistic": {"C": -1}}))


def test_predict_can_score_a_dataset_that_lacks_some_of_the_models_genes(ready):
    run_dir = clocksmith.train(ready, name="run").run_dir
    cells = make_adata(40, seed=9)[:, 5:]

    with pytest.raises(clocksmith.DataError, match="genes are not in this dataset"):
        clocksmith.predict(run_dir, cells, device="cpu")
    table = clocksmith.predict(run_dir, cells, device="cpu", missing_genes="zero")

    assert len(table) == 40
    assert table["expected_age"].between(5, 70).all()


def test_prediction_requires_gene_support_and_an_explicit_missing_policy(ready):
    run = clocksmith.train(ready, name="run", evaluate_after=False).run_dir
    cells = make_adata(20, seed=4)
    with pytest.raises(clocksmith.DataError, match="missing_genes"):
        clocksmith.predict(run, cells[:, 1:], missing_genes="zeroo")
    cells.var_names = "other_" + cells.var_names
    with pytest.raises(clocksmith.DataError, match="No matching genes"):
        clocksmith.predict(run, cells, missing_genes="zero")


@pytest.mark.parametrize("axis", ["obs_names", "var_names"])
def test_single_run_rejects_ambiguous_ids(ready, axis):
    run = clocksmith.train(ready, name="run", evaluate_after=False).run_dir
    cells = make_adata(20, seed=4)
    names = list(getattr(cells, axis))
    names[-1] = names[0]
    setattr(cells, axis, names)
    with pytest.raises(clocksmith.DataError, match="duplicate"):
        clocksmith.predict(run, cells, missing_genes="zero")


def test_a_run_can_be_named_by_a_plain_string_path(ready):
    run_dir = str(clocksmith.train(ready, name="run").run_dir)

    assert clocksmith.evaluate(run_dir, device="cpu")["accuracy"] > 0.9
    assert len(clocksmith.predict(run_dir, make_adata(20, seed=4), device="cpu")) == 20
    assert clocksmith.load_run(run_dir, device="cpu")[1].target == "age"


def test_the_latest_run_wins_a_tie_on_creation_time(ready):
    older = clocksmith.train(ready, name="older").run_dir
    newer = clocksmith.train(ready, name="newer").run_dir
    for run_dir in (older, newer):
        record = json.loads((run_dir / "run.json").read_text())
        record["created"] = "2026-01-01T00:00:00+00:00"
        (run_dir / "run.json").write_text(json.dumps(record))
    os.utime(older / "run.json", (1_000_000, 1_000_000))

    assert clocksmith.find_run(ready) == newer


def test_numeric_classes_get_a_predicted_age_plot_and_groups_a_score_plot(ready):
    config = ready.with_overrides({"evaluation.group_by": ["sex", "afca_annotation_broad"]})
    run_dir = clocksmith.train(config, name="run").run_dir

    assert (run_dir / "plots" / "expected_age_by_true_age.png").stat().st_size > 0
    for column in ("sex", "afca_annotation_broad"):
        assert (run_dir / "plots" / f"accuracy_by_{column}.png").stat().st_size > 0
