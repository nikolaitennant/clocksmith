"""Prespecified TimeFlies model comparisons used in timeflies-paper.ipynb."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

import clocksmith
from clocksmith import interpret
from clocksmith.files import METRICS_FILE
from clocksmith.pipeline import evaluation_dir

TYPES = (
    "CNS neuron",
    "sensory neuron",
    "glial cell",
    "epithelial cell",
    "muscle cell",
    "fat cell",
    "hemocyte",
    "tracheal cell",
)
SEXES = ("male", "female")


def architecture(n: int) -> dict:
    """Reconstruct the saved architecture settings, including pooling."""
    if n not in (1, 2, 3):
        raise ValueError("Use one, two or three convolution layers")
    return {
        "cnn.filters": [32, 64, 128][:n],
        "cnn.dense_units": [128, 64][:n],
        "cnn.kernel_sizes": [3] * n,
        "cnn.strides": [1] * n,
        "cnn.paddings": ["same"] * n,
        "cnn.pool_sizes": [2] * n,
        "cnn.pool_strides": [2] * n,
    }


def variants(cell_types=TYPES) -> dict[str, dict]:
    """Return model settings by panel, including both cross-sex directions."""
    runs = {
        "one-conv": architecture(1),
        "two-conv": architecture(2),
        "three-conv": architecture(3),
        "mlp": {"model.name": "mlp"},
        "shuffle": {"genes.shuffle": True},
        "lnc-only": {"genes.only_lnc": True},
        "without-lnc": {"genes.remove_lnc": True},
        "matched-non-lnc": {"genes.balance_non_lnc_to_lnc": True},
        "forest": {"model.name": "random_forest", "random_forest.n_jobs": 5},
        "logistic": {"model.name": "logistic"},
        "xgboost": {"model.name": "xgboost", "xgboost.n_jobs": 5},
    }
    for tissue in ("all", *cell_types):
        if tissue != "all":
            runs[f"joint-{tissue.replace(' ', '-')}"] = {"data.cell_type": tissue}
        for sex in SEXES:
            key = f"{sex}-{tissue.replace(' ', '-')}"
            runs[key] = {"data.sex": sex, "data.cell_type": tissue}
    return runs


def fit(atlas: Path, output: Path, key: str, device: str = "auto", seed: int = 42) -> Path:
    """Keep the same test cells and label training sex separately from scoring sex."""
    settings = variants()[key].copy()
    settings.update(
        {"evaluation.plots": False, "evaluation.shap_cells": 64, "evaluation.shap_background": 64}
    )
    result = clocksmith.train(
        atlas,
        output=output,
        dataset="timeflies-panels",
        preset="timeflies",
        device=device,
        seed=seed,
        settings=settings,
        skip_existing=True,
    )
    folder = result.run_dir
    if "data.sex" in settings:
        opposite = "male" if settings["data.sex"] == "female" else "female"
        clocksmith.evaluate(folder, sex=opposite, device=device)
    record = output / "panels" / f"{key}-{seed}.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(
        json.dumps({"key": key, "seed": seed, "folder": folder.name, "settings": settings}),
        encoding="utf8",
    )
    return folder


def panel_scores(output: Path) -> pd.DataFrame:
    """Read completed runs and cross-sex scores from their recorded directions."""
    rows = []
    for item in sorted((output / "panels").glob("*.json")):
        spec = json.loads(item.read_text(encoding="utf8"))
        run = output / "timeflies-panels" / spec["folder"]
        train = spec["settings"].get("data.sex", "all")
        for test in SEXES if train != "all" else ("all",):
            dest = run if train == test else evaluation_dir(run, sex=test)
            metrics = json.loads((dest / METRICS_FILE).read_text(encoding="utf8"))
            rows.append(
                {
                    "variant": spec["key"],
                    "seed": spec["seed"],
                    "trained_on": train,
                    "scored_on": test,
                    "cell_type": spec["settings"].get("data.cell_type", "all"),
                    "accuracy": metrics["accuracy"],
                    "f1": metrics["f1"],
                    "cells": metrics["n_cells"],
                    "depth": metrics["baselines"]["sequencing_depth"]["accuracy"],
                    "folder": str(run),
                }
            )
    return pd.DataFrame(rows)


def explain_panels(output: Path) -> None:
    """Compute SHAP only for the reference and sex-specific models."""
    for spec in (output / "panels").glob("*.json"):
        item = json.loads(spec.read_text(encoding="utf8"))
        if "data.cell_type" in item["settings"] or item["key"] == "three-conv":
            logging.info("Explaining %s", item["key"])
            interpret.explain(output / "timeflies-panels" / item["folder"])


def corrected_clock(atlas: Path, output: Path, device: str = "auto", epochs: int | None = None):
    """Fit a separate scVI sensitivity analysis on exactly the model training cells."""
    from clocksmith.batch_correction import batch_correct
    from clocksmith.data import io

    cfg = clocksmith.load_config(
        preset="timeflies",
        overrides={
            "data.file": atlas.resolve(),
            "seed": 42,
            "device": device,
            "output.root": output.resolve(),
            "data.name": "timeflies-corrected",
            "evaluation.plots": False,
            "batch_correction.max_epochs": epochs,
            "batch_correction.portable": False,  # preserve the Monte Carlo sensitivity analysis
        },
    )
    path = io.dataset_dir(cfg) / io.BATCH_CORRECTED_FILE
    if not path.exists():
        batch_correct(cfg)
    return clocksmith.train(cfg.with_overrides({"data.batch_corrected": True}), skip_existing=True)


def disease_screen(
    path: Path, output: Path, *, historical: bool = False, neurons: bool = False
) -> pd.DataFrame:
    """Match groups within age and sex. Keep historical cell statistics separate."""
    import anndata as ad

    cells = ad.read_h5ad(path)
    tables = []
    fields = ["age", "sex"]
    if neurons:
        fields.append("adfca_annotation_broad")
    for key, indices in cells.obs.groupby(fields, observed=True).indices.items():
        age, sex = key[:2]
        tissue = key[2] if neurons else "all"
        if neurons and tissue not in ("CNS neuron", "sensory neuron"):
            continue
        part = cells[indices].copy()
        if "control" not in set(part.obs.genotype) or part.obs.genotype.nunique() < 2:
            raise ValueError(f"No matched comparison for {age}, {sex}")
        table = clocksmith.differential_expression(
            part,
            by="genotype",
            reference="control",
            sample=None if historical else "sample",
            cell_level=historical,
        )
        tables.append(table.assign(age=age, sex=sex, cell_type=tissue))
    result = pd.concat(tables, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    name = "historical-wilcoxon" if historical else "sample-effects"
    if neurons:
        name += "-neurons"
    result.to_csv(output / f"{name}.csv.gz", index=False)
    return result
