"""Donor-level checks against independent calculations and deliberate failures."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import clocksmith as cs
from clocksmith.studies.folds import Fold


def test_inner_manifest_survives_csv_and_row_permutations(tmp_path):
    ids = np.repeat(["nan", "001", "1", "x,y", "δ", "z", "old"], [1, 3, 2, 2, 4, 2, 2])
    rng = np.random.default_rng(83)
    x = rng.normal(size=(len(ids), 6))
    y = pd.factorize(ids)[0]
    frame = Fold(1, tuple(np.unique(ids)), ("validation",), ("test",))
    folds = frame.inner_folds(n_splits=3, seed=18)
    dest = tmp_path / "inner.csv"
    folds.save(dest)
    assert cs.InnerFolds.load(dest) == folds
    assert folds != frame.inner_folds(n_splits=3, seed=31)

    def predict(ix):
        assert cs.inner_folds(ids[ix], n_splits=3, seed=18) == folds
        split = folds.split(ids[ix])
        assert sorted(np.concatenate([v for _, v in split])) == list(range(len(ids)))
        for (a, b), group in zip(split, folds.groups, strict=True):
            assert set(ids[ix[b]]) == set(group)
            assert set(ids[ix[a]]).isdisjoint(group)
            assert len(a) + len(b) == len(ix)
        grid = GridSearchCV(
            make_pipeline(StandardScaler(), Ridge()),
            {"ridge__alpha": [0.01, 0.1, 1.0, 10.0]},
            cv=split,
            scoring="neg_mean_squared_error",
        ).fit(x[ix], y[ix])
        return grid.best_params_, grid.predict(x)

    params, expected = predict(np.arange(len(ids)))
    for _ in range(5):
        chosen, actual = predict(rng.permutation(len(ids)))
        assert chosen == params
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    for bad in (ids[1:], [*ids, "validation"], [*ids, "test"]):
        with pytest.raises(cs.DataError, match="match"):
            folds.split(bad)


@pytest.mark.parametrize(
    "ids", [[1, "1", "x"], ["x", None], ["x", " "], ["x", " x"], ["x", "x"], "ab"]
)
def test_inner_refuses_ambiguous_or_too_few_donors(ids):
    with pytest.raises(cs.DataError):
        cs.inner_folds(ids, n_splits=2)


@pytest.mark.parametrize("body", ["x,1\nx,2", "x,1\ny,3", "x,1\ny,", "x,1\ny,1", "x,1\n,2"])
def test_corrupt_partition(tmp_path, body):
    dest = tmp_path / "groups.csv"
    dest.write_text("sample,fold\n" + body)
    with pytest.raises(cs.DataError):
        cs.InnerFolds.load(dest)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_controls_fallback_and_heldout_poison(task):
    a = pd.DataFrame(
        {
            "group": ["a", "a", "b", "b", "b"],
            "sex": ["F", "F", "M", "M", "F"],
            "age": [1, 1, 8, 8, 1],
        },
        index=list("ABCDE"),
    )
    b = pd.DataFrame(
        {"group": ["a", "c", "b", None], "sex": ["M", "F", "M", "F"]}, index=list("FGHI")
    )

    def run(a, b):
        return cs.metadata_controls(a, b, target="age", batch="group", sex="sex", task=task)

    base = run(a, b)
    pd.testing.assert_frame_equal(base, run(a, b.assign(age=-999)))
    joint = base.query("control=='batch+sex_only'").set_index("sample")
    assert joint.matched.tolist() == ["batch", "all", "batch+sex", "all"]
    assert joint.n_train.tolist() == [2, 5, 2, 5]
    if task == "regression":
        np.testing.assert_allclose(joint.predicted, [1, 3.8, 8, 3.8])
    else:
        assert joint.predicted.tolist() == ["1", "1", "8", "1"]
    for corrupt in (
        a.iloc[:1],
        b.set_axis(["F", "F", "G", "I"]),
        b.set_axis(["F", "G", "H", " E"]),
    ):
        with pytest.raises(cs.DataError):
            run(a, corrupt)
    with pytest.raises(cs.DataError):
        run(a.assign(age=np.nan), b)


def test_order_stability_detects_position_based_selection_and_aligns_probes():
    ids = np.repeat(list("abcdef"), 2)
    folds = cs.inner_folds(ids, n_splits=3)

    def predict(order, cv):
        assert all(set(ids[order[a]]).isdisjoint(ids[order[b]]) for a, b in cv)
        result = pd.Series({"sensitive": order[0], "stable": 12})
        return result if order[0] == 0 else result.iloc[::-1]

    frame = folds.order_stability(ids, predict)
    assert frame.loc["stable", "max_abs_change"] == 0
    assert frame.loc["sensitive", "max_abs_change"] == 11
    for bad in (
        pd.Series({"a": 1}),
        pd.Series({"test": np.inf}),
        pd.Series([1, 2], index=["test", "test"]),
    ):
        with pytest.raises(cs.DataError):
            folds.order_stability(ids, lambda _order, _cv, value=bad: value)
    with pytest.raises(cs.DataError):
        folds.order_stability(ids, lambda order, _cv: pd.Series({f"test{order[0]}": 1}))


def test_rank_changes_require_matching_design_and_a_unique_cutoff():
    design = pd.DataFrame({"seed": [1, 1, 2], "cohort": ["A", "B", "A"]}, index=list("abc"))
    scores = {
        k: pd.Series(v, index=["nan", "x", "y", "z"])
        for k, v in zip("abc", ([4, 3, 1, 0], [1, 4, 3, 0], [5, 0, 0, 0]), strict=True)
    }
    scores["a"].loc["unshared"] = 999
    pairs = cs.ranking_sensitivity(scores, design, top=2).set_index("factor")
    assert len(pairs) == 2
    assert pairs.loc["cohort", "shared"] == 1
    assert pairs.loc["cohort", "jaccard"] == pytest.approx(1 / 3)
    assert pairs.loc["cohort", "common"] == 4
    assert not pairs.loc["seed", "supported"]
    assert np.isnan(pairs.loc["seed", "shared"])
    scores["c"].loc[["x", "y"]] = 3
    assert not cs.ranking_sensitivity(scores, design, top=2).iloc[1].supported
    for bad in (design.iloc[:-1], design.assign(seed=0), design.assign(cohort=None)):
        with pytest.raises(cs.DataError):
            cs.ranking_sensitivity(scores, bad, top=2)
    with pytest.raises(cs.DataError, match="common"):
        cs.ranking_sensitivity(scores, design, top=5)


def test_support_preserves_constant_violations_and_column_identity():
    train = pd.DataFrame(
        {"rare": [0.0, 0.002], "constant": [0.0, 0.0], "flat": [9.0, 9.0]}, index=["x", "y"]
    )
    test = pd.DataFrame(
        {"constant": [2.0, 0.0], "flat": [9.0, 9.0], "rare": [0.91, 0.002]}, index=["a", "b"]
    )
    res = cs.feature_support(train, test)
    assert res.outside.tolist() == [2, 0]
    assert res.newly_variable.tolist() == [1, 0]
    assert res.loc["a", "constant_example"] == "constant"
    assert res.loc["a", "feature"] == "rare"
    assert res.loc["a", "max_abs_z"] == pytest.approx(909.0)
    pd.testing.assert_frame_equal(
        res, cs.feature_support(train.iloc[::-1, ::-1], test.iloc[:, ::-1])
    )
    subset = cs.feature_support(train[["constant"]], test[["constant"]])
    assert subset.max_abs_z.isna().all()
    assert subset.newly_variable.tolist() == [1, 0]
    for invalid in (
        test.assign(rare=np.inf),
        test.drop(columns="rare"),
        test.set_axis(["x", "b"]),
        test.set_axis(["flat", "rare", "rare"], axis=1),
    ):
        with pytest.raises(cs.DataError):
            cs.feature_support(train, invalid)


def test_roundoff_in_constant_does_not_create_a_huge_z_score():
    train = pd.DataFrame({"stable": [1.0, 1.0 + 1e-14], "tiny": [0.0, 2e-15]}, index=["a", "b"])
    test = pd.DataFrame({"stable": [1.0 + 2e-14, 1.02], "tiny": [3e-15, 0.0]}, index=["c", "d"])
    out = cs.feature_support(train, test)
    assert out.feature.tolist() == ["tiny", "tiny"]
    assert out.newly_variable.tolist() == [0, 1]
    assert out.outside.tolist() == [1, 1]


@pytest.mark.parametrize("use_sparse", [True, False])
def test_report_independent_samples_and_train_only_support(tmp_path, use_sparse):
    labels = np.tile([1, 9, 1, 9], 3)
    ids = [f"id{i}" for i in range(12)]
    reps = np.tile([3, 2, 1, 2], 3)
    obs = pd.DataFrame(
        {"donor": np.repeat(ids, reps), "age": np.repeat(labels, reps)},
        index=[f"cell{j}" for j in range(sum(reps))],
    )
    obs["batch"] = np.where(obs.age == 1, "a", "b")
    obs["sex"] = np.tile(["F", "M"], len(obs) // 2)
    # Mixed batches must not silently pick the first observation for this donor.
    obs.loc["cell0", "batch"] = "b"
    x = np.random.default_rng(42).poisson(4, size=(len(obs), 9)).astype(float)
    x[:, 0] = np.repeat([100, 0, 0, 0, 500, 0, 0, 0, 0, 2, 1, 1], reps)
    data = ad.AnnData(sparse.csr_matrix(x) if use_sparse else x, obs=obs)
    study = cs.prepare(data, age="age", sample="donor", batch="batch", preprocessing="manual")
    result = cs.benchmark(
        study,
        models="ridge",
        task="regression",
        folds=[ids[i : i + 4] for i in (0, 4, 8)],
        output=tmp_path,
    )
    support = pd.read_csv(tmp_path / "feature-support.csv", index_col="sample")
    assert support.loc["id0", "train_max"] == 2
    assert support.loc["id0", "value"] == pytest.approx(100, abs=1e-12)
    assert support.loc["id0", "train_sd"] == pytest.approx(np.sqrt(0.5))
    controls = pd.read_csv(tmp_path / "controls.csv")
    batch = controls.query("control=='batch_only'").set_index("sample")
    assert batch.loc["id0", "matched"] == "all"
    assert batch.loc["id0", "predicted"] == 5
    assert batch.loc["id2", "predicted"] == 1
    assert batch.loc["id2", "n_train"] == 2
    result.predictions["predicted"] = 99.0
    html = result.report().read_text()
    assert "Controls matching or beating" in html
    assert "feature-support.csv" in html
