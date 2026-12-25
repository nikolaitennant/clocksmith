"""Reproducibility checks for named clocks and gene lists."""

import numpy as np
import pandas as pd
import pytest
import torch

import clocksmith as cs
from clocksmith.models.neural import build_network


def test_gated_mlp_first_projection():
    assert "gated_mlp" in cs.catalog()["models"]
    cfg = cs.Config().with_overrides({"model.name": "gated_mlp", "mlp.hidden_layers": [10, 7]})
    network = build_network(cfg, 8, 3)
    assert isinstance(network.layers[1], torch.nn.GLU)
    assert network.layers[3].in_features == 5
    assert network(torch.zeros(4, 8)).shape == (4, 3)
    for bad in ([], [3], [0], [10, -1]):
        with pytest.raises(cs.ConfigError, match="even first"):
            cfg.with_overrides({"mlp.hidden_layers": bad})


def test_rankings_on_common_genes_only(tmp_path):
    frame = pd.DataFrame({"gene": ["absent", "z", "nan", "a"], "importance": [9, 2, 2, 1]})
    path = tmp_path / "importance.csv"
    frame.to_csv(path, index=False)
    inputs = {"A": path, "B": pd.Series({"z": 1, "a": 3, "nan": 2, "other": 6})}
    ranks = cs.ranking_stability(inputs, top=2, reference=["z", "nan"])
    assert ranks.index.tolist() == ["nan", "a", "z"]
    assert ranks.top_count.tolist() == [2, 1, 1]
    assert ranks.top_fraction.tolist() == [1, 0.5, 0.5]
    assert ranks.in_reference.tolist() == [True, False, True]
    assert ranks.loc["nan", ["rank_A", "rank_B", "mean_rank"]].tolist() == [1.5, 2, 1.75]
    with pytest.raises(cs.DataError, match="Tie at the top-1"):
        cs.ranking_stability(inputs, top=1)
    for bad in [["other"], ["a", "a"], [], [""]]:
        with pytest.raises(cs.DataError, match=r"(?i)reference"):
            cs.ranking_stability(inputs, top=2, reference=bad)
    with pytest.raises(cs.DataError, match="common"):
        cs.ranking_stability(inputs, top=4)
    with pytest.raises(cs.DataError, match="variation"):
        cs.ranking_stability({**inputs, "C": pd.Series({"a": 0, "z": 0})}, top=1)
    with pytest.raises(cs.DataError, match="unique"):
        cs.gene_importance(pd.Series([1, 2], index=[1, "1"]))


def test_disjoint_sparse_models_cannot_agree_by_alphabetical_zero_padding():
    a = pd.Series(0.0, index=[f"g{i:03}" for i in range(1000)])
    b = a.copy()
    a["g998"] = b["g999"] = 1
    scores = {"a": a, "b": b.iloc[::-1]}
    row = cs.compare_rankings(scores, top=100).iloc[0]
    assert not row.supported
    assert row.shared is None
    assert np.isnan(row.overlap)
    assert np.isnan(row.fisher_p)
    assert row.spearman == pytest.approx(-1 / 999)
    with pytest.raises(cs.DataError, match="Tie at the top-100"):
        cs.ranking_stability(scores, top=100)
    unique = cs.compare_rankings(scores, top=1).iloc[0]
    assert unique.supported
    assert unique.overlap == 0
    assert unique.fisher_p == 1
    assert cs.ranking_stability(scores, top=1).top_count.max() == 1


def predictions(positive=None, *, estimates=None):
    t = pd.DataFrame(
        {"animal": ["a", "a", "a", "b"], "age": [0, 0, 0, 1], "fold": [1, 1, 1, 2]},
        index=list("wxyz"),
    )
    if estimates is None:
        t["probability_1"] = positive
        t["probability_0"] = 1 - t.probability_1
    else:
        t["predicted"] = estimates
    return cs.import_predictions(
        t,
        target="age",
        sample="animal",
        units="days",
        provenance="test",
        classes=["0", "1"] if estimates is None else None,
    )


def test_paired_accuracy_by_sample():
    a = predictions([0, 0, 0, 0])
    b = predictions([1, 1, 0, 1])
    b.predictions = b.predictions.iloc[::-1, ::-1]
    results = {"candidate": b, "control": a}
    report = cs.compare_clocks(results, reference="control", repeats=100)
    assert report.loc["control", "accuracy"] == 0.75
    assert report.loc["candidate", "accuracy"] == 0.5
    assert report.loc["candidate", "unit_accuracy"] == pytest.approx(2 / 3)
    assert report.loc["candidate", "delta"] == pytest.approx(1 / 6)
    assert report.worst_sample.tolist() == ["a", "b"]
    assert report.wins.tolist() == report.losses.tolist() == [1, 0]
    assert report.ties.tolist() == [0, 2]
    assert report.loc["candidate", "lower"] < 0 < report.loc["candidate", "upper"]
    pd.testing.assert_frame_equal(
        report, cs.compare_clocks(results, reference="control", repeats=100)
    )


def test_paired_error_of_means():
    a = predictions(estimates=[-1, 0, 1, 5])
    b = predictions(estimates=[0, 0, 0, 1])
    report = cs.compare_clocks({"candidate": b, "control": a}, reference="control", repeats=50)
    assert report.loc["control", "mae"] == 1.5
    assert report.loc["control", "unit_mae"] == 2
    assert report.loc["candidate", "delta"] == -2
    assert report.loc["candidate", "wins"] == report.loc["candidate", "ties"] == 1
    assert report.loc["control", "worst_score"] == 4
    for result in (a, b):
        result.predictions = result.predictions.iloc[-1:]
    one = cs.compare_clocks({"candidate": b, "control": a}, reference="control")
    assert np.isnan(one.loc["candidate", "lower"])


@pytest.mark.parametrize(
    "fault", ["ids", "sample", "target", "labels", "units", "fold", "split", "overlap"]
)
def test_unpaired_tables_are_rejected(fault):
    a, b = predictions([0, 0, 0, 1]), predictions([1, 1, 0, 1])
    if fault == "ids":
        b.predictions.index = list("abcd")
    elif fault == "labels":
        b.predictions = b.predictions.rename(columns={"probability_1": "probability_2"})
    elif fault == "units":
        b.units = "weeks"
    elif fault == "split":
        for result in (a, b):
            result.predictions.loc["w", "fold"] = 2
    elif fault == "overlap":
        b.compatibility["overlap"] = ["a"]
    else:
        b.predictions.loc["w", {"sample": "animal", "target": "age", "fold": "fold"}[fault]] = (
            "b" if fault == "sample" else 2
        )
    with pytest.raises(cs.DataError):
        cs.compare_clocks({"a": a, "b": b}, reference="a")


def test_comparison_needs_real_identifiers():
    a = predictions([0, 0, 0, 1])
    b = predictions([1, 0, 1, 1])
    for result in (a, b):
        result.predictions = result.predictions.reset_index(drop=True)
    with pytest.raises(cs.DataError, match="observation IDs"):
        cs.compare_clocks({"a": a, "b": b}, reference="a")
    for result in (a, b):
        result.predictions.index = list("abcd")
        result.predictions["fold"] = ["", "", "", "outer"]
    with pytest.raises(cs.DataError, match="complete fold"):
        cs.compare_clocks({"a": a, "b": b}, reference="a")
    with pytest.raises(cs.DataError, match="sample IDs"):
        cs.import_predictions(
            a.predictions.assign(animal=" "),
            target="age",
            sample="animal",
            units="days",
            provenance="sample",
        )
