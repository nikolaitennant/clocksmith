"""Four additional exploratory clocks, complementing the two fly-head benchmarks.

Use prepared AnnData from prepare_public.py and the mouse and Davie brain datasets
described in docs/guide/collection.md. All models and folds are specified before
scoring. No model is selected from test performance.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

import clocksmith
from clocksmith.pipeline import evaluation_dir

LOG = logging.getLogger(__name__)
RECIPES = {
    "PeterPan": ("peterpan.h5ad", "animal", "random_forest", "classification"),
    "HickoryDickory": ("tms_brain.h5ad", "mouse", "mlp", "regression"),
    "BrainWave": ("davie2018_brain.h5ad", "library", "random_forest", "classification"),
    "EarlyBird": ("earlybird.h5ad", "series", "random_forest", "classification"),
}


def partition(obs: pd.DataFrame, group: str) -> list[list[str]]:
    """Rotate whole samples through test, validation and training roles."""
    if group == "series":
        if (
            set(obs.series) != {"1", "2"}
            or obs.groupby("age", observed=True).series.nunique().min() != 2
        ):
            raise ValueError("EarlyBird requires both time courses at every age")
        return [["1"], ["2"]]
    samples = obs[["age", group]].astype(str).drop_duplicates()
    if not samples[group].is_unique:
        raise ValueError(f"Some {group} labels span ages")
    ages = samples.groupby("age", sort=True)
    n_folds = int(ages.size().min())
    if n_folds < 3:
        raise ValueError("Need at least three samples per age for disjoint validation")
    rng = np.random.default_rng(42)
    order = [rng.permutation(sorted(block[group])) for _, block in ages]
    return [[str(key) for ids in order for key in ids[i::n_folds]] for i in range(n_folds)]


def fit_fold(name, cells, groups, index, output, device):
    """Fit one fold and return its out-of-sample predictions and depth baseline."""
    _, group, model, task = RECIPES[name]
    test = groups[index]
    mask = cells.obs[group].isin(test)
    settings = {
        "evaluation.plots": False,
        "holdout.n_cells": 0.1,
        "random_forest.n_estimators": 64,
        "random_forest.max_depth": 16,
        "random_forest.min_samples_leaf": 3,
        "random_forest.n_jobs": 6,
        "training.epochs": 15,
        "training.patience": 3,
        "training.batch_size": 256,
        "mlp.hidden_layers": [128, 32],
        "normalize": model == "mlp",
    }
    external = group == "series"
    if external:
        # Fixed RF uses no early stopping. Internal cell-level scores are discarded.
        pool = cells[~mask.to_numpy()].copy()
        settings["holdout.n_cells"] = 0.01
    else:
        pool = cells
        settings.update(
            {
                "holdout.group_by": group,
                "holdout.test_groups": test,
                "holdout.validation_groups": groups[(index + 1) % len(groups)],
            }
        )
    result = clocksmith.train(
        pool,
        dataset=f"{name}-{index + 1}",
        model=model,
        task=task,
        output=output,
        seed=42,
        settings=settings,
        device=device,
        skip_existing=True,
        evaluate_after=not external,
    )
    folder = result.run_dir
    scores = result.evaluation
    if external:
        other = cells[mask.to_numpy()].copy()
        scores = clocksmith.evaluate(folder, data=other, device=device)
        folder = evaluation_dir(folder, data=other)
    pred = pd.read_csv(folder / "predictions.csv", index_col=0)
    if not pred.index.equals(cells.obs_names[mask]):
        raise ValueError("Predictions do not match the requested test samples")
    metric = "mae" if task == "regression" else "accuracy"
    LOG.info("%s fold %d %s %.4f", name, index + 1, metric, scores[metric])
    return pred, {
        "fold": index + 1,
        "test": ",".join(test),
        "cells": len(pred),
        "score": scores[metric],
        "depth": scores["baselines"]["sequencing_depth"][metric],
        "run": result.run_dir.name,
    }


def benchmark(name: str, data: Path, output: Path, device: str) -> dict:
    """Summarise outcomes per independent unit as well as per cell."""
    filename, group, _, task = RECIPES[name]
    source = data / filename
    output.mkdir(parents=True, exist_ok=True)
    stamp = output / f"{name}.sha256"
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if stamp.exists() and stamp.read_text() != digest:
        raise ValueError("Input changed, choose a fresh results folder")
    stamp.write_text(digest)
    cells = ad.read_h5ad(source)
    if name == "BrainWave":
        # Ages with at least three distinct libraries, specified from the metadata.
        cells = cells[cells.obs.age.astype(str).isin(["0", "3", "6", "9", "30"]).to_numpy()].copy()
    folds = partition(cells.obs, group)
    parts, rows = [], []
    for i in range(len(folds)):
        pred, row = fit_fold(name, cells, folds, i, output, device)
        parts.append(pred)
        rows.append(row)
    table = pd.concat(parts, verify_integrity=True)
    if set(table.index) != set(cells.obs_names):
        raise ValueError("Incomplete test coverage")
    unit = "library" if group == "series" else group
    if task == "regression":
        by_unit = table.groupby(unit)[["age", "predicted"]].mean()
        by_unit["score"] = (by_unit.age - by_unit.predicted).abs()
        per_cell = (table.age - table.predicted).abs()
    else:
        per_cell = table.age == table.predicted
        by_unit = (
            table.assign(score=per_cell)
            .groupby(unit)
            .agg(age=("age", "first"), cells=("age", "size"), score=("score", "mean"))
        )
    by_unit.to_csv(output / f"{name}-units.csv")
    summary = pd.DataFrame(rows)
    summary.to_csv(output / f"{name}-folds.csv", index=False)
    return {
        "clock": name,
        "metric": "mae" if task == "regression" else "accuracy",
        "cells": len(table),
        "units": len(by_unit),
        "unit": unit,
        "folds": len(folds),
        "per_cell": per_cell.mean(),
        "by_unit": by_unit.score.mean(),
        "depth_per_cell": np.average(summary.depth, weights=summary.cells),
    }


def run(data: Path, output: Path, device: str = "auto") -> pd.DataFrame:
    """Run each prespecified recipe and checkpoint the comparison after each clock."""
    records = []
    for name in RECIPES:
        records.append(benchmark(name, data, output, device))
        LOG.info("%s", records[-1])
        pd.DataFrame(records).to_csv(output / "collection.csv", index=False)
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    run(args.data, args.output, args.device)
