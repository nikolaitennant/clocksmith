"""Check matched explanations against independent fits, identities and analytic attributions."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

import clocksmith as cs
from clocksmith.studies import explanations

pytest.importorskip("shap")


@pytest.fixture
def grid(tmp_path):
    data = cs.datasets.synthetic()
    data.var_names = ["nan", "0001", *data.var_names[2:]]
    # Unbalanced number of cells per animal and different numbers of animals per fold.
    data = data[
        (data.obs.animal != "animal-00") | (data.obs_names.isin(["cell-0", "cell-1"]))
    ].copy()
    study = cs.prepare(data, sample="animal", units="months", layer="X")
    return cs.compare_recipes(
        study,
        "ridge",
        preprocessing=["raw", "log"],
        task="regression",
        folds=4,
        seeds=[3, 5],
        device="cpu",
        output=tmp_path,
    )


def test_linear_explanation_matches_manual_shap_on_unequal_folds(grid):
    result = grid.explain(per_sample=2)
    assert result.design.to_dict("index") == {
        "raw/ridge": {"preprocessing": "raw", "model": "ridge"},
        "log/ridge": {"preprocessing": "log", "model": "ridge"},
    }
    assert len(result.coverage) == 16
    assert result.coverage.shared_genes.eq(48).all()
    assert set(result.importance.index) >= {"nan", "0001"}
    probes = result.panels.query("role=='test'")
    assert probes.observation.is_unique
    assert probes.groupby("sample").size().eq(2).all()
    assert probes["sample"].nunique() == 18
    for tag, bench in grid.benchmarks.items():
        cells = bench.plan.study.cells
        counts = pd.DataFrame(cells.X, index=cells.obs_names, columns=cells.var_names)
        x = (
            counts
            if tag == "raw/ridge"
            else np.log1p(counts.div(counts.sum(axis=1), axis=0) * 10000)
        )
        pieces = []
        for fold in bench.plan.folds:
            panel = result.panels[result.panels.fold == fold.number]
            bg = panel[panel.role == "background"]
            test = panel[panel.role == "test"]
            assert set(bg["sample"]) == set(fold.train)
            assert set(test["sample"]) == set(fold.test)
            assert set(panel["sample"]).isdisjoint(fold.validation)
            assert set(bg.observation).isdisjoint(test.observation)
            assert cells.obs.loc[panel.observation, "animal"].tolist() == panel["sample"].tolist()
            train = cells.obs.animal.isin(fold.train)
            estimator = Ridge().fit(x.loc[train], cells.obs.age.loc[train])
            # For a linear predictor, phi_j = w_j (x_j - mean_j(background)).
            delta = x.loc[test.observation] - x.loc[bg.observation].mean()
            pieces.append((delta * estimator.coef_).abs())
        actual = result.importance[tag].reindex(cells.var_names)
        np.testing.assert_allclose(actual, pd.concat(pieces).mean(), rtol=2e-4, atol=2e-5)
        for seed in [3, 5]:
            np.testing.assert_allclose(result.by_seed[tag, seed].reindex(actual.index), actual)
    shared = set.intersection(*(set(col.nlargest(8).index) for _, col in result.importance.items()))
    pair = result.sensitivity(top=8).iloc[0]
    assert pair.factor == "preprocessing"
    assert pair.shared == len(shared)
    stats = result.stability(top=8)
    assert set(stats[stats.top_count == 2].index) == shared
    assert stats.top_count.sum() == 16


def test_background_only_change_preserves_test_ids(grid):
    obs = grid.benchmarks["raw/ridge"].plan.study.cells.obs
    a = obs.groupby("animal").cumcount() % 2 == 0
    original = grid.explain(subset=a, seed=7)
    changed = grid.explain(subset=a.iloc[::-1], background=~a, seed=7)
    test = original.panels.role == "test"
    pd.testing.assert_frame_equal(original.panels[test], changed.panels[test])
    assert a.loc[original.panels.observation].all()
    assert not a.loc[changed.panels[~test].observation].any()
    assert not original.importance.equals(changed.importance)
    assert not list(grid.output.rglob("shap_values.npz"))


def test_invalid_panels_and_overlapping_partitions_fail_before_explaining(grid, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid design reached SHAP")

    monkeypatch.setattr(explanations, "_shap_values", unexpected)
    p = grid.benchmarks["raw/ridge"].plan
    obs = p.study.cells.obs
    mask = obs.animal.notna()
    for bad in [
        mask.iloc[:-1],
        mask.astype(int),
        mask.astype("boolean").mask(mask),
        mask.reset_index(drop=True),
        mask.to_numpy(),
    ]:
        with pytest.raises(cs.DataError, match="boolean"):
            grid.explain(background=bad)
    for bad_size in [True, 0, 1.5]:
        with pytest.raises(cs.DataError, match="per_sample"):
            grid.explain(per_sample=bad_size)
    with pytest.raises(cs.DataError, match="per_sample"):
        grid.explain(per_sample=3)
    with pytest.raises(cs.DataError, match="No eligible"):
        grid.explain(subset=~mask)
    f = p.folds[0]
    for b in grid.benchmarks.values():
        b.plan.folds[0] = replace(f, train=(*f.train, f.test[0]))
    with pytest.raises(cs.DataError, match="partition"):
        grid.explain()


def test_changed_predictions_even_outside_probes_and_changed_counts_fail(grid):
    bench = grid.benchmarks["raw/ridge"]
    p = bench.plan
    obs = p.study.cells.obs
    subset = obs.groupby("animal").cumcount() == 0
    row = obs.index[obs.animal.isin(p.folds[0].test) & ~subset][0]
    old = bench.predictions.loc[row, "predicted"]
    bench.predictions.loc[row, "predicted"] = old + 1
    with pytest.raises(cs.DataError, match="reproduce"):
        grid.explain(subset=subset)
    bench.predictions.loc[row, "predicted"] = old
    p.study.cells.X[0, 0] += 1
    with pytest.raises(cs.DataError, match="original fit"):
        grid.explain()


def test_genes_missing_from_one_fit_are_excluded_not_zero_filled(grid, monkeypatch):
    def scores(bench, fold, *args):
        s = pd.Series({"b": 2.0, "a": 3.0, "c": 1.0})
        if fold.number == 2 and bench.plan.study.recipe == "log":
            return {3: s.drop("a"), 5: s}
        return {3: s, 5: s}

    monkeypatch.setattr(explanations, "_explain_fold", scores)
    result = grid.explain()
    assert list(result.importance.index) == ["b", "c"]
    assert result.coverage.fitted_genes.eq(2).sum() == 1
    assert result.coverage.shared_genes.eq(2).all()
    assert result.sensitivity(top=1).shared.item() == 1
    result.importance.loc["c"] = 2
    assert not result.sensitivity(top=1).supported.item()
    with pytest.raises(cs.DataError, match="variation"):
        result.stability(top=1)
    result.importance.loc["c"] = 0
    with pytest.raises(cs.DataError, match="zero"):
        result.stability(top=2)


def test_neural_multiclass_explanations_share_the_same_inputs(tmp_path):
    study = cs.prepare(cs.datasets.synthetic(), sample="animal", units="months", layer="X").bulk()
    result = cs.compare_recipes(
        study,
        {"ridge": {}, "small": {"model.name": "mlp", "mlp.hidden_layers": [8]}},
        preprocessing=["raw", "log"],
        folds=3,
        settings={"training.epochs": 2},
        device="cpu",
        output=tmp_path,
    )
    first = result.explain()
    repeat = result.explain()
    pd.testing.assert_frame_equal(first.panels, repeat.panels)
    np.testing.assert_allclose(first.importance, repeat.importance, atol=1e-7)
    assert len(first.panels.query("role=='test'")) == 18
    assert first.importance.shape == (48, 4)
    assert (first.importance >= 0).all().all()
    assert first.sensitivity(top=5).factor.value_counts().to_dict() == {
        "preprocessing": 2,
        "model": 2,
    }
    assert all(first.importance.max() > 0)
