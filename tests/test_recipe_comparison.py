"""Check paired model and preprocessing comparisons against independent fits."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

import clocksmith as cs


@pytest.fixture
def study():
    return cs.prepare(cs.datasets.synthetic(), sample="animal", units="months", layer="X")


def test_pooled_grid_matches_independent_ridge_and_replays_count_layer(tmp_path):
    cells = cs.datasets.synthetic()
    cells.layers["counts"] = cells.X.copy()
    cells.X = np.zeros_like(cells.X)
    path = tmp_path / "counts.h5ad"
    cells.write_h5ad(path)
    study = cs.prepare(path, sample="animal", units="months", layer="counts").bulk()
    before = study.cells.X.copy()
    result = cs.compare_recipes(
        study,
        {"ridge": {}, "compact": {"model.name": "cnn", **cs.cnn_settings(filters=[8], dense=[8])}},
        preprocessing=["log", "raw"],
        task="regression",
        folds=3,
        seeds=[7, 3],
        settings={"training.epochs": 2},
        device="cpu",
        output=tmp_path / "grid",
    )
    assert list(result.grid) == ["log", "raw"]
    assert list(result.grid.index) == ["ridge", "compact"]
    assert result.scores.reference.unique().tolist() == ["log/ridge"]
    assert result.scores.samples.eq(18).all()
    assert study.parent.recipe == study.recipe == "auto"
    assert np.count_nonzero((study.cells.X - before).data) == 0
    first = result.benchmarks["log/ridge"].plan
    for name, bench in result.benchmarks.items():
        p = bench.plan
        recipe, label = name.split("/")
        assert p.seeds == [7, 3]
        assert p.folds == first.folds
        assert not p.weights
        assert list(p.variants) == [label]
        assert bench.predictions.clocksmith_model.eq(label).all()
        assert result.grid.loc[label, recipe] == pytest.approx(bench.scores()["unit_mae"])
        saved = cs.read_plan(p.output / "study.yaml")
        assert saved.study.parent.recipe == saved.study.recipe == recipe
        assert saved.study.parent.decisions["layer"] == "counts"
        assert saved.folds == p.folds
        if label == "compact":
            assert saved.config(p.folds[0], 7, label).cnn.filters == (8,)

    # Sum the original counts by animal, then apply each transform independently.
    counts = pd.DataFrame(cells.layers["counts"]).groupby(cells.obs.animal.to_numpy()).sum()
    ages = cells.obs.groupby("animal", observed=True).age.first()
    errors = {}
    for recipe in ("log", "raw"):
        x = counts if recipe == "raw" else np.log1p(counts.div(counts.sum(axis=1), axis=0) * 1e4)
        bench = result.benchmarks[f"{recipe}/ridge"]
        actual = bench.predictions.set_index("animal").predicted
        for fold in first.folds:
            train, test = list(fold.train), list(fold.test)
            estimator = Ridge().fit(x.loc[train], ages.loc[train])
            np.testing.assert_allclose(
                actual.loc[test], estimator.predict(x.loc[test]), rtol=1e-4, atol=1e-4
            )
        errors[recipe] = (actual - ages).abs()
    paired = errors["raw"] - errors["log"]
    row = result.scores.loc["raw/ridge"]
    assert row.delta == pytest.approx(paired.mean())
    assert row.wins == (paired < 0).sum()
    assert row.losses == (paired > 0).sum()
    html = (result.output / "index.html").read_text("utf8")
    assert "Mean absolute error in months" in html
    assert "recipe-4/index.html" in html
    assert "sequencing depth" in html
    assert json.loads((result.output / "comparison.json").read_text("utf8"))["reference"] == (
        "log/ridge"
    )
    left, right = result.benchmarks["log/ridge"], result.benchmarks["raw/compact"]
    mixed = cs.ensemble([left, right])
    expected = (left.predictions.predicted + right.predictions.predicted) / 2
    np.testing.assert_allclose(mixed.predictions.predicted, expected)
    assert "(log)" in mixed.provenance
    assert "(raw)" in mixed.provenance


def test_classification_preserves_animal_weights_and_resumes(study, tmp_path):
    cells = study.cells
    unequal = cells[(cells.obs.animal != "animal-00") | (cells.obs_names == "cell-0")].copy()
    source = cs.prepare(unequal, sample="animal", units="months", preprocessing="manual")
    groups = [list(f.test) for f in cs.plan(source, folds=3, split_seed=8).folds]
    models = {"small": {"model.name": "mlp", "mlp.hidden_layers": [8]}, "ridge": {}}
    options = {
        "folds": groups,
        "settings": {"training.epochs": 2},
        "device": "cpu",
        "output": tmp_path,
    }
    result = cs.compare_recipes(source, models, **options)
    assert list(result.grid) == ["manual"]
    for label in models:
        bench = result.benchmarks[f"manual/{label}"]
        assert [list(f.test) for f in bench.plan.folds] == groups
        frame = bench.predictions
        correct = frame.predicted.astype(str).eq(frame.age.astype(str))
        expected = correct.groupby(frame.animal).mean().mean()
        assert result.grid.loc[label, "manual"] == pytest.approx(expected)
    assert "Accuracy per sample" in (tmp_path / "index.html").read_text("utf8")
    a, b = result.benchmarks.values()
    pooled = cs.ensemble([a, b])
    columns = a.predictions.filter(regex="^probability_").columns
    expected_probs = (a.predictions[columns] + b.predictions[columns]) / 2
    np.testing.assert_allclose(pooled.predictions[columns], expected_probs)
    labels = expected_probs.idxmax(axis=1).str.removeprefix("probability_")
    accuracy = labels.eq(cells.obs.age.astype(str).loc[labels.index])
    by_animal = accuracy.groupby(a.predictions.animal, observed=True).mean()
    assert pooled.scores()["unit_accuracy"] == pytest.approx(by_animal.mean())
    repeated = cs.compare_recipes(source, models, **options)
    pd.testing.assert_frame_equal(result.scores, repeated.scores)
    with pytest.raises(cs.DataError, match="Comparison changed"):
        cs.compare_recipes(source, dict(reversed(models.items())), **options)
    with pytest.raises(cs.DataError, match="recipe comparison"):
        source.benchmark(models=["ridge"], folds=groups, output=tmp_path)


@pytest.mark.parametrize(
    ("preprocessing", "message"),
    [
        ("log", "list"),
        ([], "list"),
        (["auto", "log"], "equivalent"),
        (["log", "manual"], "count data"),
        (["raw", "raw"], "distinct"),
        (["raw", "scvi"], "batch column"),
        (["raw"], "at least two"),
    ],
)
def test_preflight_rejects_unusable_comparisons(study, tmp_path, preprocessing, message):
    with pytest.raises(cs.ClocksmithError, match=message):
        cs.compare_recipes(study, "ridge", preprocessing=preprocessing, output=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("recipe", ["manual", "inspect"])
def test_already_prepared_data_cannot_be_relabelled_as_counts(study, recipe, tmp_path):
    preprocessed = cs.prepare(study.cells, sample="animal", units="days", preprocessing=recipe)
    with pytest.raises(cs.DataError, match="raw counts"):
        cs.compare_recipes(preprocessed, "ridge", preprocessing=["log", "raw"], output=tmp_path)
    assert not list(tmp_path.iterdir())


def test_units_invalid_architecture_and_unrelated_output_fail_before_fitting(study, tmp_path):
    with pytest.raises(cs.DataError, match="age units"):
        cs.compare_recipes(cs.prepare(study.cells), ["mlp", "ridge"], output=tmp_path)
    with pytest.raises(cs.ConfigError, match="even"):
        cs.compare_recipes(
            study, {"ridge": {}, "gated_mlp": {"mlp.hidden_layers": [3]}}, output=tmp_path
        )
    assert not list(tmp_path.iterdir())
    sentinel = tmp_path / "index.html"
    sentinel.write_text("keep", encoding="utf8")
    with pytest.raises(cs.DataError, match="empty output"):
        cs.compare_recipes(study, ["ridge", "mlp"], output=tmp_path)
    assert sentinel.read_text("utf8") == "keep"


def test_ignored_architecture_and_duplicate_presets_are_not_comparisons(study, tmp_path):
    with pytest.raises(cs.ConfigError, match="No selected model"):
        cs.compare_recipes(study, ["ridge", "mlp"], settings=cs.cnn_settings(), output=tmp_path)
    with pytest.raises(cs.ConfigError, match=r"ignores cnn\.dropout"):
        cs.compare_recipes(study, {"ridge": {}, "mlp": {"cnn.dropout": 0.7}}, output=tmp_path)
    identical = {
        name: {"model.name": "cnn", **cs.cnn_settings(name)} for name in ("large", "timeflies")
    }
    with pytest.raises(cs.ConfigError, match="same settings"):
        cs.compare_recipes(study, identical, output=tmp_path)
    with pytest.raises(cs.ConfigError, match="require scvi"):
        cs.compare_recipes(study, ["ridge", "mlp"], correction={"max_epochs": 1}, output=tmp_path)
    assert not list(tmp_path.iterdir())


def test_preflight_checks_each_transform_before_fitting(study, tmp_path):
    cells = study.cells.copy()
    cells.obs["batch"] = np.where(cells.obs.animal == "animal-00", "rare", "common")
    cohort = cs.prepare(cells, sample="animal", units="months", batch="batch")
    with pytest.raises(cs.DataError, match="every batch"):
        cs.compare_recipes(cohort, "ridge", preprocessing=["log", "scvi"], folds=3, output=tmp_path)
    assert not list(tmp_path.iterdir())
