"""The gene-axis CNN, cell filters, depth baseline, expected age and group scores."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

import clocksmith
from clocksmith import evaluation
from clocksmith.config import load_config
from clocksmith.data import io
from clocksmith.data.prepare import filter_cells
from clocksmith.errors import ConfigError, DataError
from clocksmith.models.networks import GeneCNN


@pytest.fixture
def ready(project):
    clocksmith.create_holdout(project)
    return project


# ------------------------------------------------------------- gene_cnn


def test_gene_cnn_output_shape_and_gene_axis():
    model = GeneCNN(
        n_genes=100, n_outputs=4, filters=(4, 8), kernel_sizes=(5, 5), pool_sizes=(2, 2)
    )
    assert model(torch.randn(6, 100)).shape == (6, 4)
    # One input channel: the kernel slides over genes instead of treating them as channels.
    assert model.features[0].in_channels == 1
    assert model.features[0].kernel_size == (5,)


def test_gene_cnn_depends_on_gene_order_and_the_published_cnn_does_not():
    from clocksmith.models.networks import CNN

    torch.manual_seed(0)
    x = torch.randn(5, 40)
    permutation = torch.randperm(40)

    gene_cnn = GeneCNN(
        n_genes=40, n_outputs=3, filters=(4,), kernel_sizes=(5,), pool_sizes=(2,)
    ).eval()
    assert not torch.allclose(gene_cnn(x), gene_cnn(x[:, permutation]), atol=1e-4)

    cnn = CNN(n_genes=40, n_outputs=3).eval()
    with torch.no_grad():
        permuted = CNN(n_genes=40, n_outputs=3).eval()
        permuted.load_state_dict(cnn.state_dict())
        permuted.features[0].weight.copy_(cnn.features[0].weight[:, permutation, :])
    # Permuting the genes and the first layer's weights together changes nothing:
    # for the published CNN gene order is only a labelling.
    torch.testing.assert_close(cnn(x), permuted(x[:, permutation]), atol=1e-5, rtol=0)


def test_gene_cnn_trains_end_to_end(ready):
    config = ready.with_overrides(
        {
            "model.name": "gene_cnn",
            "gene_cnn": {"filters": [8, 16], "kernel_sizes": [5, 5], "pool_sizes": [2, 2]},
            "training.epochs": 15,
        }
    )
    result = clocksmith.train(config, name="gene_cnn")
    assert result.evaluation["accuracy"] > 0.9
    again = clocksmith.evaluate(result.run_dir, device=config.device)
    assert again["accuracy"] == result.evaluation["accuracy"]


def test_gene_cnn_block_settings_must_line_up():
    with pytest.raises(ValueError, match="one entry per convolution block"):
        GeneCNN(n_genes=10, n_outputs=2, filters=(4, 8), kernel_sizes=(3,), pool_sizes=(2, 2))


# ----------------------------------------------------------- data.where


def test_where_keeps_only_matching_cells(adata):
    config = load_config(overrides={"data.where": {"genotype": "control", "age": [30, 50]}})
    kept = filter_cells(adata, config, "train")
    assert set(kept.obs["genotype"]) == {"control"}
    assert set(kept.obs["age"].astype(str)) == {"30", "50"}


def test_where_applies_to_training_and_evaluation_alike(ready):
    config = ready.with_overrides({"data.where": {"age": ["30", "50", "70"]}})
    result = clocksmith.train(config, name="older")

    _, preprocessor, _ = clocksmith.load_run(result.run_dir)
    assert preprocessor.classes == ("30", "50", "70")
    table = pd.read_csv(result.run_dir / "predictions.csv", dtype={"age": str})
    assert set(table["age"]) == {"30", "50", "70"}
    assert len(result.evaluation["confusion_matrix"]) == 3


def test_where_reports_unknown_columns_and_values(adata):
    with pytest.raises(DataError, match="'plate'"):
        filter_cells(adata, load_config(overrides={"data.where": {"plate": ["a"]}}), "train")
    with pytest.raises(DataError, match=r"no cells with genotype in \['tau'\].*ab42"):
        filter_cells(adata, load_config(overrides={"data.where": {"genotype": "tau"}}), "train")
    with pytest.raises(ConfigError, match=r"data\.where\.genotype"):
        load_config(overrides={"data.where": {"genotype": {"is": "control"}}})


# ------------------------------------------------------- depth baseline


def test_depth_baseline_is_at_chance_when_depth_is_uninformative(ready):
    result = clocksmith.train(ready, name="run")
    depth = result.evaluation["baselines"]["sequencing_depth"]
    assert depth["accuracy"] < 0.45
    assert result.evaluation["accuracy"] > depth["accuracy"] + 0.4


def test_depth_baseline_exposes_a_class_that_differs_only_in_depth(ready):
    """Double the counts of one age and depth alone should pick it out."""
    cells = io.load(ready)
    is_young = (cells.obs["age"] == "5").to_numpy()
    counts = cells.X.toarray()
    counts[is_young] *= 4
    cells.X = counts
    cells.write_h5ad(ready.data.file)

    result = clocksmith.train(ready, name="run")
    young = result.evaluation["baselines"]["sequencing_depth"]["per_class"]["5"]
    assert young["recall"] > 0.95
    assert young["precision"] > 0.95


def test_depth_features_match_on_sparse_and_dense(adata):
    sparse_features = evaluation.depth_features(adata.X)
    dense = adata.X.toarray()
    np.testing.assert_allclose(sparse_features, evaluation.depth_features(dense))
    np.testing.assert_allclose(sparse_features[:, 0], np.log1p(dense.sum(axis=1)))
    np.testing.assert_allclose(sparse_features[:, 1], np.log1p((dense > 0).sum(axis=1)))


# --------------------------------------------------------- expected age


def test_expected_value_is_the_probability_weighted_class_value():
    probabilities = np.array([[1.0, 0, 0, 0], [0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5]])
    expected = evaluation.expected_value(probabilities, ("5", "30", "50", "70"))
    np.testing.assert_allclose(expected, [5.0, 17.5, 60.0])
    assert evaluation.expected_value(probabilities[:, :2], ("control", "ab42")) is None


def test_expected_age_is_written_and_scored(ready):
    result = clocksmith.train(ready, name="run")
    table = pd.read_csv(result.run_dir / "predictions.csv", index_col=0)

    probabilities = table[[f"probability_{age}" for age in (5, 30, 50, 70)]].to_numpy()
    np.testing.assert_allclose(table["expected_age"], probabilities @ [5, 30, 50, 70], rtol=1e-5)
    error = (table["expected_age"] - table["age"]).abs().mean()
    assert result.evaluation["expected_value_mae"] == pytest.approx(error, rel=1e-5)
    assert error < 5


def test_no_expected_value_for_named_classes(ready):
    result = clocksmith.train(ready.with_overrides({"data.target": "sex"}), name="run")
    assert "expected_value_mae" not in result.evaluation
    assert "expected_sex" not in pd.read_csv(result.run_dir / "predictions.csv").columns


# --------------------------------------------------------- group scores


def test_group_scores_add_up_to_the_overall_score(ready):
    config = ready.with_overrides({"evaluation.group_by": ["sex", "genotype"]})
    result = clocksmith.train(config, name="run")

    groups = pd.read_csv(result.run_dir / "metrics_by_group.csv")
    assert set(groups["column"]) == {"sex", "genotype"}
    for _, rows in groups.groupby("column"):
        assert rows["n_cells"].sum() == result.evaluation["n_cells"]
        weighted = (rows["accuracy"] * rows["n_cells"]).sum() / rows["n_cells"].sum()
        assert weighted == pytest.approx(result.evaluation["accuracy"])

    table = pd.read_csv(result.run_dir / "predictions.csv", dtype={"age": str, "predicted": str})
    females = table[table["sex"] == "female"]
    reported = groups[(groups["column"] == "sex") & (groups["group"] == "female")].iloc[0]
    assert reported["accuracy"] == pytest.approx((females["predicted"] == females["age"]).mean())


def test_group_scores_for_regression(ready):
    config = ready.with_overrides(
        {"evaluation.group_by": ["sex"], "model.task": "regression", "model.name": "logistic"}
    )
    run_dir = clocksmith.train(config, name="run").run_dir
    groups = pd.read_csv(run_dir / "metrics_by_group.csv")
    assert {"mae", "rmse", "r2", "n_cells"} <= set(groups.columns)
    json.loads((run_dir / "metrics.json").read_text(), parse_constant=pytest.fail)


def test_unknown_group_column_is_reported(ready):
    with pytest.raises(DataError, match=r"evaluation\.group_by: \['plate'\]"):
        clocksmith.train(ready.with_overrides({"evaluation.group_by": ["plate"]}), name="run")
