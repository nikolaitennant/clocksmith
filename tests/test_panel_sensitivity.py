"""Study-level transfer checks against held-out predictions, including broken inputs."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.linear_model import Ridge

import clocksmith as cs


def _study(*, classes=False):
    cells = cs.datasets.synthetic()
    if classes:
        cells.obs["age"] = cells.obs["age"].map({3: "early", 12: "middle", 24: "late"})
    cells.X = sparse.csr_matrix(cells.X)
    return cs.prepare(cells, age="age", sample="animal", units="months")


@pytest.fixture
def fit(tmp_path):
    return _study().benchmark(
        # Resolve the sparse solver tightly enough to compare against a dense SVD.
        models={"ridge": {"model.options.tol": 1e-6}},
        task="regression",
        folds=3,
        output=tmp_path,
        device="cpu",
    )


def test_replay_normalizes_after_masking_and_keeps_animals_intact(fit):
    cells = fit.plan.study.cells
    keep = cells.var_names[8:]
    before = fit.predictions.copy()
    table = fit.panel_sensitivity(keep)
    assert table.index.is_unique
    assert len(table) == 18
    assert table.cells.eq(24).all()
    assert table.missing_genes.eq(8).all()
    assert table.required_genes.eq(48).all()
    assert table.empty_cells.eq(0).all()
    assert table.model.eq("ridge").all()
    assert table.abs_shift.max() > 0.1
    assert table.panel_estimate.lt(0).all()
    assert table.panel_estimate_outside.all()

    def normalize(x):
        return np.log1p(x * (10000 / x.sum(axis=1, keepdims=True)))

    for fold in fit.plan.folds:
        train = cells.obs.animal.isin(fold.train).to_numpy()
        test = cells.obs.animal.isin(fold.test).to_numpy()
        raw = cells.X.toarray().astype(float)
        model = Ridge(solver="svd").fit(normalize(raw[train]), cells.obs.age[train])
        small = raw[test].copy()
        small[:, :8] = 0
        key = cells.obs.animal[test]
        ref = pd.Series(model.predict(normalize(small)), index=key.index).groupby(key).mean()
        assert table.index[table.fold == fold.number].tolist() == sorted(fold.test)
        np.testing.assert_allclose(table.loc[ref.index, "panel_estimate"], ref, atol=1e-3)
    np.testing.assert_allclose(table.age_shift, table.panel_estimate - table.estimate)
    np.testing.assert_allclose(
        table.panel_mae, abs(table.panel_estimate - table.observed.astype(float))
    )
    assert table.mae.mean() == pytest.approx(fit.scores()["unit_mae"])
    pd.testing.assert_frame_equal(before, fit.predictions)
    pd.testing.assert_frame_equal(table, fit.panel_sensitivity(["other", *reversed(keep)]))
    full = fit.panel_sensitivity(cells.var_names)
    np.testing.assert_allclose(full.age_shift, 0, atol=1e-6)


@pytest.mark.parametrize("categorical", [True, False])
def test_classifier_reports_flips_and_probability_changes(tmp_path, categorical):
    fit = _study(classes=categorical).benchmark(
        models=["logistic"],
        settings={"logistic.C": 0.01, "logistic.max_iter": 5000},
        task="classification",
        folds=3,
        seeds=[1, 2],
        output=tmp_path,
        device="cpu",
    )
    table = fit.panel_sensitivity(fit.plan.study.cells.var_names[8:])
    assert table.accuracy.mean() == pytest.approx(fit.scores()["unit_accuracy"])
    assert table.flip_rate.between(0, 1).all()
    assert table.flip_rate.max() > 0
    assert table.probability_shift.between(0, 1).all()
    assert ("age_shift" in table) != categorical
    assert ("panel_mae" in table) != categorical
    full = fit.panel_sensitivity(fit.plan.study.cells.var_names)
    np.testing.assert_allclose(full.probability_shift, 0, atol=1e-6)
    assert full.flip_rate.eq(0).all()


def test_bad_identifiers_and_missing_support(fit):
    for panel in ([], ["gene-1", "gene-1"], ["", "gene-1"], [" gene-1"], ["gene-1", None]):
        with pytest.raises(cs.DataError, match="gene IDs"):
            fit.panel_sensitivity(panel)
    with pytest.raises(cs.DataError, match="matching genes"):
        fit.panel_sensitivity(["unknown"])
    short = fit.panel_sensitivity(["gene-1"])
    assert short.empty_cells.sum() > 0
    assert short.cells.sum() == len(fit.predictions)


def test_one_unsupported_animal_is_not_an_intercept_only_prediction(tmp_path):
    study = _study()
    x = study.cells.X.toarray()
    x[:24, :12] = 0
    study.cells.X = x
    fit = study.benchmark(models="ridge", task="regression", output=tmp_path, folds=3)
    with pytest.raises(cs.DataError, match="animal-00"):
        fit.panel_sensitivity(study.cells.var_names[:12])


def test_missing_or_modified_run_never_retrains(fit):
    folder = fit.best().runs[0]
    (folder / "run.json").rename(folder / "old.json")
    with pytest.raises(cs.DataError, match="fit"):
        fit.panel_sensitivity(["gene-1"])
    assert not (folder / "run.json").exists()


def test_changed_inputs_or_selections_are_rejected(fit):
    genes = ["gene-1", "gene-2"]
    first = fit.predictions.index[0]
    saved = fit.predictions.loc[first, "predicted"]
    fit.predictions.loc[first, "predicted"] += 2
    with pytest.raises(cs.DataError, match="reproduce"):
        fit.panel_sensitivity(genes)
    fit.predictions.loc[first, "predicted"] = saved
    fit.plan.study.cells.X.data[0] += 1
    with pytest.raises(cs.DataError, match="fit"):
        fit.panel_sensitivity(genes)
    fit.plan.study.cells.X.data[0] -= 1
    path = fit.plan.output / "validation-1.json"
    saved = json.loads(path.read_text("utf8"))
    path.write_text(json.dumps({**saved, "model": "changed"}), encoding="utf8")
    with pytest.raises(cs.DataError, match="selection"):
        fit.panel_sensitivity(genes)
    path.unlink()
    with pytest.raises(cs.DataError, match="selection"):
        fit.panel_sensitivity(genes)


def test_scvi_requires_the_full_encoder(fit):
    fit.plan.study.recipe = "scvi"
    with pytest.raises(cs.DataError, match="scVI"):
        fit.panel_sensitivity(["gene-1"])


def test_follow_each_fold_winner_including_weighted_ensemble(tmp_path):
    cells = cs.datasets.synthetic()
    cells.obs["animal"] = cells.obs.animal.astype("category")
    study = cs.prepare(cells, age="age", sample="animal")
    variants = {
        k: {
            "model.name": "ridge",
            "genes.include": list(cells.var_names[i::2]),
            "genes.version": "1",
        }
        for i, k in enumerate(("a", "b"))
    }
    weights = {"a": 2, "b": 1}
    fit = study.benchmark(
        models=variants,
        folds=4,
        seeds=[1, 2],
        ensemble=weights,
        task="regression",
        output=tmp_path,
        device="cpu",
    )
    keep = cells.var_names[4:]
    table = fit.panel_sensitivity(keep)
    assert "ensemble" in set(table.model)
    assert set(table.model) & {"a", "b"}
    files = pd.read_csv(tmp_path / "fits.csv")
    for fold in fit.plan.folds:
        winner = fit.choices.loc[fit.choices.fold == fold.number, "selected"].item()
        query = cells[cells.obs.animal.isin(fold.test).to_numpy(), keep]
        members = weights if winner == "ensemble" else {winner: 1}
        expected = np.zeros(query.n_obs)
        for label, weight in members.items():
            paths = files.loc[(files.fold == fold.number) & (files.model == label), "run"]
            estimates = [
                cs.predict(tmp_path / path, query, device="cpu", missing_genes="zero").predicted
                for path in paths
            ]
            expected += weight * np.mean(estimates, axis=0) / sum(members.values())
        per_animal = pd.Series(expected).groupby(query.obs.animal.astype(str).to_numpy()).mean()
        part = table.loc[per_animal.index]
        assert part.model.eq(winner).all()
        assert part.missing_genes.eq(2 * len(members)).all()
        np.testing.assert_allclose(part.panel_estimate, per_animal, atol=1e-5)
    # A matching gene in one component cannot rescue a missing component.
    with pytest.raises(cs.DataError, match="matching genes"):
        fit.panel_sensitivity(cells.var_names[::2])


def test_incomplete_or_relabelled_predictions_stop_replay(fit):
    original = fit.predictions
    fit.predictions = original.iloc[1:]
    with pytest.raises(cs.DataError, match="rows"):
        fit.panel_sensitivity(["gene-1"])
    fit.predictions = original.assign(animal="someone-else")
    with pytest.raises(cs.DataError, match="reproduce"):
        fit.panel_sensitivity(["gene-1"])
    fit.predictions = original.drop(columns="clocksmith_model")
    with pytest.raises(cs.DataError, match="selection"):
        fit.panel_sensitivity(["gene-1"])
    fit.predictions = original.assign(clocksmith_fold=pd.NA)
    with pytest.raises(cs.DataError, match="selection"):
        fit.panel_sensitivity(["gene-1"])
