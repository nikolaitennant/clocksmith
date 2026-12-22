"""Nothing in the package may depend on the fly atlas's column names."""

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

import clocksmith
from clocksmith import eda
from clocksmith.config import load_config

CELL_TYPES = ("B cell", "T cell", "monocyte")


def make_blood(n_cells: int = 300, seed: int = 0) -> ad.AnnData:
    """Cells labelled by type, with no age, sex, dataset or annotation columns."""
    rng = np.random.default_rng(seed)
    cell_type = rng.choice(CELL_TYPES, size=n_cells)
    counts = rng.poisson(1.0, size=(n_cells, 45)).astype(np.float32)
    for i, name in enumerate(CELL_TYPES):
        rows = cell_type == name
        counts[rows, i * 15 : (i + 1) * 15] += rng.poisson(6.0, size=(rows.sum(), 15))
    obs = pd.DataFrame(
        {"cell_type": pd.Categorical(cell_type), "donor": rng.choice(["d1", "d2"], n_cells)},
        index=[f"barcode_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=[f"GENE{i}" for i in range(45)])
    return ad.AnnData(sparse.csr_matrix(counts), obs=obs, var=var)


def test_a_dataset_with_none_of_the_fly_columns_runs_end_to_end(tmp_path):
    blood = tmp_path / "donors.h5ad"
    make_blood().write_h5ad(blood)
    config = load_config(
        overrides={
            "data.file": str(blood),
            "data.target": "cell_type",
            "output.root": str(tmp_path / "results"),
            "holdout.n_cells": 60,
            "holdout.stratify_by": ["cell_type"],
            "evaluation.group_by": ["donor"],
            "training.epochs": 8,
            "device": "cpu",
        }
    )

    assert (eda.run(config) / "report.html").exists()
    result = clocksmith.train(config, name="run")

    assert result.evaluation["accuracy"] > 0.9
    # Classes that are not numbers have no expected value.
    assert "expected_value_mae" not in result.evaluation
    unlabelled = make_blood(40, seed=1)
    unlabelled.obs = unlabelled.obs[[]]
    table = clocksmith.predict(result.run_dir, unlabelled, device="cpu")
    assert set(table["predicted"]) <= set(CELL_TYPES)
    assert [f"probability_{name}" for name in CELL_TYPES] == list(table.columns[1:])
