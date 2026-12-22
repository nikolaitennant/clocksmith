"""Shared fixtures: a small synthetic dataset with a learnable age signal."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import clocksmith
from clocksmith.config import Config, load_config

AGES = ("5", "30", "50", "70")
N_GENES = 60


def make_adata(n_cells: int = 400, seed: int = 0) -> ad.AnnData:
    """Sparse counts where each age raises expression in its own block of genes."""
    rng = np.random.default_rng(seed)
    age = rng.choice(AGES, size=n_cells)
    counts = rng.poisson(1.0, size=(n_cells, N_GENES)).astype(np.float32)
    block = 10
    for i, label in enumerate(AGES):
        counts[age == label, i * block : (i + 1) * block] += rng.poisson(
            6.0, size=((age == label).sum(), block)
        )
    obs = pd.DataFrame(
        {
            "age": pd.Categorical(age),
            "sex": pd.Categorical(
                rng.choice(["male", "female", "mix"], n_cells, p=[0.45, 0.45, 0.1])
            ),
            "genotype": pd.Categorical(rng.choice(["control", "ab42"], n_cells)),
            "afca_annotation_broad": pd.Categorical(rng.choice(["neuron", "glia"], n_cells)),
        },
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    names = [f"lnc_{i}" if i % 6 == 0 else f"gene_{i}" for i in range(N_GENES)]
    return ad.AnnData(sparse.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=names))


@pytest.fixture(autouse=True, scope="session")
def _subprocesses_import_the_same_package():
    """Tests that start a fresh interpreter must get this checkout of clocksmith."""
    source = str(Path(clocksmith.__file__).parents[1])
    previous = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [source, previous]))
    yield
    if previous is None:
        del os.environ["PYTHONPATH"]
    else:
        os.environ["PYTHONPATH"] = previous


@pytest.fixture(autouse=True)
def _fresh_logging():
    """The command line sets clocksmith's log level; put it back after each test."""
    logger = logging.getLogger("clocksmith")
    level, handlers = logger.level, list(logger.handlers)
    yield
    logger.setLevel(level)
    logger.handlers[:] = handlers


@pytest.fixture
def adata() -> ad.AnnData:
    return make_adata()


@pytest.fixture
def project(tmp_path) -> Config:
    """A config pointing at a small synthetic dataset, with results in a temporary folder."""
    data_file = tmp_path / "synthetic_head.h5ad"
    make_adata().write_h5ad(data_file)
    return load_config(
        overrides={
            "data.file": str(data_file),
            "output.root": str(tmp_path / "results"),
            "holdout.n_cells": 100,
            "training.epochs": 8,
            "device": "cpu",
        }
    )
