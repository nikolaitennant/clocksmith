"""Checks must report design problems without changing the dataset or choosing a split."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import clocksmith
from clocksmith.cli import main
from clocksmith.data import io
from tests.conftest import make_adata


def study():
    cells = make_adata(60)
    cells.obs["age"] = np.repeat([5, 25, 45], 20)
    cells.obs["library"] = np.repeat(list("abcdef"), 10)
    cells.obs["dataset"] = pd.Categorical(np.where(cells.obs["age"] == 5, "FCA", "AFCA"))
    cells.obs["condition"] = np.tile(np.repeat(["control", "treated"], 10), 3)
    counts = np.zeros(cells.shape, dtype=np.float32)
    counts[:, 0] = cells.obs["age"].to_numpy()
    cells.X = sparse.csr_matrix(counts)
    return cells


def test_sample_depth_and_batch_are_reported_without_mutation():
    cells = study()
    before = cells.copy()
    result = clocksmith.check(cells, sample="library")
    assert result.n_samples == 6
    assert result.depth_r == pytest.approx(1)
    assert any("dataset' isolates age 5." in line for line in result.warnings)
    assert any("r = +1.00" in line for line in result.warnings)
    assert not any("Only one sample" in line for line in result.warnings)
    pd.testing.assert_frame_equal(cells.obs, before.obs)
    assert (cells.X != before.X).nnz == 0


def test_cells_do_not_count_as_replicates():
    result = clocksmith.check(study(), sample="library", group_by=["condition"])
    assert any("Only one sample in 6 of 6" in line for line in result.warnings)


def test_no_sample_or_uninformative_samples_give_no_correlation():
    cells = study()
    assert clocksmith.check(cells).depth_r is None
    cells.obs["library"] = "one"
    assert clocksmith.check(cells, sample="library").depth_r is None
    cells.obs["library"] = np.repeat(list("abcdef"), 10)
    cells.X = np.ones(cells.shape)
    assert clocksmith.check(cells, sample="library").depth_r is None
    cells.obs["age"] = np.repeat(["young", "old"], 30)
    assert clocksmith.check(cells, sample="library").depth_r is None


@pytest.mark.parametrize(
    "matrix", [np.asarray, sparse.csr_matrix, sparse.csc_matrix, sparse.csr_array, sparse.csc_array]
)
def test_counts_and_explicit_gene_checks(matrix):
    cells = study()
    counts = cells.X.toarray()
    counts[0, 0] = 0
    counts[1, 0] = 0.5
    counts[2, 0] = -2
    cells.X = matrix(counts)
    result = clocksmith.check(
        cells, expect_zero=[("dataset", "FCA", "lnc_0"), ("dataset", "FCA", "gene_1")]
    )
    assert any("1 non-integer" in line for line in result.warnings)
    assert any("1 negative" in line for line in result.warnings)
    assert any("zero total counts: 1" in line for line in result.warnings)
    assert any("18 of 20" in line for line in result.warnings)
    assert not any("gene_1" in line for line in result.warnings)


def test_a_config_honours_the_counts_layer_and_filters_without_creating_results(project):
    cells = study()
    cells.layers["counts"] = cells.X.copy()
    cells.X = np.full(cells.shape, 1.5)
    cells.write_h5ad(project.data.file)
    config = project.with_overrides({"data.layer": "counts", "data.where.dataset": "AFCA"})
    result = clocksmith.check(config, sample="library")
    assert (result.n_cells, result.n_samples) == (40, 4)
    assert not any("non-integer" in line for line in result.warnings)
    assert not io.dataset_dir(config).exists()


def test_check_reports_the_actual_study_design_on_the_command_line(project, capsys):
    study().write_h5ad(project.data.file)
    args = ["check", str(project.data.file), "--sample", "library", "--group-by", "condition"]
    assert main([*args, "--expect-zero", "dataset", "FCA", "lnc_0"]) == 0
    output = capsys.readouterr()
    assert "Samples: 6" in output.out
    assert "r = +1.000" in output.out
    assert "Only one sample" in output.err
    assert "Expected zero for lnc_0" in output.err
    assert main(["check", str(project.data.file), "--sample", "absent"]) == 1
    assert "absent" in capsys.readouterr().err


def test_training_warns_about_batch_and_checks_only_training_rows(project, caplog):
    from clocksmith.data.holdout import held_out_mask

    cells = make_adata()
    cells.obs["dataset"] = pd.Categorical(np.where(cells.obs["age"] == "5", "FCA", "AFCA"))
    counts = cells.X.toarray()
    counts[held_out_mask(project, cells), 0] = 0.5
    cells.X = counts
    cells.write_h5ad(project.data.file)
    clocksmith.train(project, model="logistic", evaluate_after=False)
    assert "isolates age 5" in caplog.text
    assert "non-integer" not in caplog.text


def test_unknown_gene_does_not_pass_a_zero_check():
    with pytest.raises(clocksmith.DataError, match="absent"):
        clocksmith.check(study(), expect_zero=[("dataset", "FCA", "absent")])
