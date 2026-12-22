"""Check the scientific meaning of scores against known counts and independent arithmetic."""

from __future__ import annotations

from math import fsum, log2

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import clocksmith as cs
from clocksmith.studies.pooling import _bags


def _study(values, ages, prefix, names):
    obs = pd.DataFrame(
        {"age": ages, "animal": [f"{prefix}{i}" for i in range(len(ages))]},
        index=[f"c{i}" for i in range(len(ages))],
    )
    data = ad.AnnData(values, obs=obs, var=pd.DataFrame(index=names))
    return cs.prepare(data, age="age", sample="animal", preprocessing="raw", units="days")


def _panel(source=True):
    young, old = ([2, 50, 30], [50, 5, 0]) if source else ([20, 50, 0], [2, 2, 30])
    rows = np.array([young, young, old, old])
    values = np.column_stack([rows, [10] * 4, [0] * 4, 246 - rows.sum(axis=1)])
    names = ["rise", "fall", "loss", "flat", "silent", "rest"]
    if not source:
        values = sparse.csr_matrix(values[:, ::-1])
        names.reverse()
    return cs.age_trajectory(_study(values, [2, 2, 14, 14], "a" if source else "b", names))


def test_opposites_ties_and_first_age_only_detection():
    result = cs.replicate_genes(
        _panel(),
        _panel(False),
        {"fixed": ["rise", "fall", "loss", "flat", "absent"]},
        min_coverage=0.8,
    )
    row = result.summary.iloc[0]
    assert (row.measured, row.agree, row.oppose, row.ties) == (4, 1, 2, 1)
    assert row.coverage_ok
    assert row.agreement == pytest.approx((0 + 1 + 0 + 0.5) / 4)
    signed = result.genes.set_index("gene").signed_rho
    assert signed.loc[["rise", "fall", "loss", "flat"]].tolist() == pytest.approx([-1, 1, -1, 0])
    assert row.signed_rho == pytest.approx((-1 + 1 - 1 + 0) / 4)
    assert result.genes.target_status.tolist() == ["detected"] * 4 + ["absent"]
    # Two distinct objects may refer to the same animals.
    overlap = cs.replicate_genes(_panel(), _panel(), {"genes": ["loss"]})
    assert any("Sample IDs overlap" in w for w in overlap.warnings)


def test_consensus_and_absolute_change_use_detected_genes():
    scores = {
        "one": pd.Series({"rise": 4, "loss": 3, "flat": 2, "fall": 1, "silent": 100}),
        "two": pd.Series({"rise": 1, "loss": 3, "flat": 2, "fall": 4, "silent": 100}),
    }
    result = cs.rank_gene_panels(_panel(), {"model": scores}, top=1)
    # Neither model chose loss first. Its ranks of 2 and 2 beat 1 and 4.
    assert result.panels == {"model": ["loss"], "absolute_change": ["loss"]}
    assert set(result.stability.gene) == {"rise", "loss", "flat", "fall"}
    scores["one"].loc["rise"] = -1
    with pytest.raises(cs.DataError, match="nonnegative"):
        cs.rank_gene_panels(_panel(), {"model": scores}, top=1)


def test_empty_sample_cannot_contribute_normalised_expression():
    study = _study(np.array([[2, 3], [0, 0], [3, 2]]), [3, 3, 5], "a", ["gene", "rest"])
    with pytest.raises(cs.DataError, match="zero total"):
        cs.age_trajectory(study)


def _trace(count, ages, prefix):
    values = np.column_stack([count, 256 - np.array(count)])
    return cs.age_trajectory(_study(values, ages, prefix, ["gene", "rest"]))


def test_uneven_groups_do_not_create_trends_or_reversals_from_roundoff():
    ages = [2] * 2 + [8] * 5 + [11] * 3 + [21] * 5
    constant = _trace([8] * len(ages), ages, "a")
    assert constant.genes.effect.eq(0).all()
    assert constant.genes.rho.eq(0).all()
    assert not constant.genes.reversal.any()
    assert constant.leave_one_out(["gene", "rest"]).eq(0).all().all()

    rising = _trace([2] * 2 + [8] * 13, ages, "b")
    assert not rising.genes.loc["gene", "reversal"]
    assert rising.genes.loc["gene", "rho"] == pytest.approx(0.7745966692414834)
    result = cs.replicate_genes(constant, rising, {"flat": ["gene"]})
    assert result.summary.iloc[0].agreement == 0.5


def test_omissions_match_rebuilding_the_endpoint_means():
    ages = [2, 2, 14, 14]
    a = [2, 8, 8, 8]
    b = [11, 13, 10, 25]
    tr = _trace(a, ages, "a")
    other = _trace(b, ages, "b")
    result = cs.replicate_genes(tr, other, {"panel": ["gene"]})

    def contrast(counts, omit):
        def mean(age):
            values = [
                log2(1 + 1_000_000 * count / 256)
                for i, count in enumerate(counts)
                if i != omit and ages[i] == age
            ]
            return fsum(values) / len(values)

        return mean(14) - mean(2)

    assert len(result.omissions) == 8
    for row in result.omissions.itertuples():
        i = int(row.sample[1:])
        src = contrast(a, i if row.study == "source" else None)
        dest = contrast(b, i if row.study == "target" else None)
        same = 0.5 if src * dest == 0 else float(src * dest > 0)
        assert row.agreement == same
        assert row.delta == same - 1
    assert tr.leave_one_out(["gene"]).loc["a0", "gene"] == 0


def test_pooling_uses_unique_cells_and_same_cells_for_every_method():
    # Each cell expresses its own marker. A duplicated draw will change the total.
    a = ad.AnnData(
        np.eye(30),
        obs=pd.DataFrame(
            {"age": np.repeat([3, 9, 15], 10), "animal": np.repeat(["A", "B", "C"], 10)},
            index=[f"c{i}" for i in range(30)],
        ),
    )
    study = cs.prepare(a, age="age", sample="animal", units="days", preprocessing="raw")
    logs, bulk, sizes = _bags(study, ["B", "C", "A"], 9, 19)
    assert sizes.tolist() == [9, 9, 9]
    for j, start in enumerate([10, 20, 0]):
        markers = logs[j * 9 : (j + 1) * 9].toarray().argmax(axis=1)
        assert len(set(markers)) == 9
        assert set(markers) <= set(range(start, start + 10))
        assert set(np.flatnonzero(bulk[j])) == set(markers)
        np.testing.assert_allclose(bulk[j, markers], np.log1p(1e4 / 9), rtol=1e-6)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_pooling_predictions_are_blind_to_held_out_ages(task):
    cells = cs.datasets.synthetic()
    options = {"age": "age", "sample": "animal", "units": "months", "preprocessing": "raw"}
    config = {
        "task": task,
        "folds": 3,
        "genes": 10,
        "max_cells": 8,
        "equal_cells": True,
        "epochs": 2,
        "width": 6,
        "device": "cpu",
    }
    original = cs.pooling_benchmark(cs.prepare(cells, **options), **config)
    groups = original.selection.test.tolist()
    changed = cells.copy()
    held = changed.obs.animal.isin(groups[0])
    ages = changed.obs.age.unique()
    swapped = dict(zip(ages, np.roll(ages, 1), strict=True))
    changed.obs["age"] = changed.obs.age.where(~held, changed.obs.age.map(swapped))
    assert (changed.obs.age[held] != cells.obs.age[held]).all()
    config["folds"] = groups
    check = cs.pooling_benchmark(cs.prepare(changed, **options), **config)
    for method, result in original.predictions.items():
        values = result.predictions.loc[groups[0]]
        cols = [name for name in values if name.startswith("probability_") or name == "predicted"]
        assert cols
        pd.testing.assert_frame_equal(
            values[cols], check.predictions[method].predictions.loc[groups[0], cols]
        )
