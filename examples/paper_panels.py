"""Prespecified TimeFlies model comparisons used in timeflies-paper.ipynb."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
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


def feature_variants(
    *,
    annotation: str,
    version: str,
    coding: str,
    noncoding: str,
    cell_types=TYPES[:5],
    highly_variable: int = 5000,
) -> dict[str, dict]:
    """Compare two annotated gene types and a training-only variable-gene subset."""
    if coding == noncoding:
        raise ValueError("Choose distinct coding and noncoding annotation values")
    settings = {"genes.annotation": annotation, "genes.version": version}
    panels = {
        "coding": {**settings, "genes.types": [coding]},
        "noncoding": {**settings, "genes.types": [noncoding]},
        "variable": {"genes.highly_variable": highly_variable},
    }
    return {
        f"{label}-{tissue.replace(' ', '-')}": {"data.cell_type": tissue, **opts}
        for tissue in cell_types
        for label, opts in panels.items()
    }


def check_features(atlas: Path, panels: dict[str, dict]) -> None:
    """Check the annotation before scheduling the first full-atlas fit."""
    import anndata as ad

    from clocksmith.data.genes import select_genes

    cells = ad.read_h5ad(atlas, backed="r")
    try:
        for settings in panels.values():
            config = clocksmith.load_config(preset="timeflies", overrides=settings)
            select_genes(cells.var_names, config.genes, var=cells.var)
    finally:
        cells.file.close()


def fit(
    atlas: Path,
    output: Path,
    key: str,
    device: str = "auto",
    seed: int = 42,
    *,
    plan: dict[str, dict] | None = None,
) -> Path:
    """Keep the same test cells and label training sex separately from scoring sex."""
    settings = (variants() if plan is None else plan)[key].copy()
    if not key or any(c in key for c in ("/", "\\", ":")):
        raise ValueError("Use a panel name without path separators")
    settings.update(
        {"evaluation.plots": False, "evaluation.shap_cells": 64, "evaluation.shap_background": 64}
    )
    record = output / "panels" / f"{key}-{seed}.json"
    if record.exists() and json.loads(record.read_text(encoding="utf8"))["settings"] != settings:
        raise ValueError(f"Panel {key} has different settings. Choose a new output directory.")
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
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(
        json.dumps({"key": key, "seed": seed, "folder": folder.name, "settings": settings}),
        encoding="utf8",
    )
    return folder


def panel_scores(output: Path, plan: dict[str, dict] | None = None) -> pd.DataFrame:
    """Read completed runs and cross-sex scores from their recorded directions."""
    rows = []
    for item in sorted((output / "panels").glob("*.json")):
        spec = json.loads(item.read_text(encoding="utf8"))
        if plan and spec["key"] in plan:
            expected = plan[spec["key"]]
            if any(spec["settings"].get(k) != v for k, v in expected.items()):
                raise ValueError(f"Saved settings differ from the plan for {spec['key']}")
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


def coverage(table: pd.DataFrame, variants, seeds) -> pd.DataFrame:
    """Report missing and extra seeds for each planned fit before drawing panels."""
    wanted = set(seeds)
    rows = []
    for label in variants:
        observed = set(table.loc[table.variant == label, "seed"]) if not table.empty else set()
        rows.append(
            {
                "variant": label,
                "expected": len(wanted),
                "observed": len(observed),
                "missing": sorted(wanted - observed),
                "extra": sorted(observed - wanted),
                "complete": wanted <= observed,
            }
        )
    return pd.DataFrame(rows)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _identity(run: Path) -> dict:
    info = json.loads((run / "run.json").read_text(encoding="utf8"))
    files = {
        name: _digest(run / name)
        for name in ("gene_importance.csv", "config.yaml", "preprocessor.json", "gene-panel.json")
        if (run / name).exists()
    }
    result = {
        "input_signature": info.get("input_signature"),
        "build": info.get("clocksmith"),
        "files": files,
        "shap_background": "unrecorded",
        "shap_cells": "unrecorded",
    }
    if (run / "shap_values.npz").is_file():
        with np.load(run / "shap_values.npz", allow_pickle=False) as saved:
            for key in ("cells", "background"):
                if key in saved:
                    result[f"shap_{key}"] = saved[key].astype(str).tolist()
    return result


def write_manifest(table: pd.DataFrame, folder: Path, variants, seeds) -> pd.DataFrame:
    """Write a private record of every fit, its SHAP selections and test IDs."""
    report = coverage(table, variants, seeds)
    folder.mkdir(parents=True, exist_ok=True)
    report.to_csv(folder / "seed-coverage.csv", index=False)
    fits = {}
    tests = {}
    for row in table.itertuples():
        run = Path(row.folder)
        key = f"{row.variant}-{row.seed}"
        if key not in fits:
            fits[key] = {
                **_identity(run),
                "variant": row.variant,
                "seed": row.seed,
                "training_sex": row.trained_on,
                "run": run.name,
                "tests": {},
            }
        record = fits[key]
        if row.scored_on in record["tests"] or record["run"] != run.name:
            raise ValueError(f"Ambiguous run or duplicate evaluation for {key}")
        dest = run if row.trained_on == row.scored_on else evaluation_dir(run, sex=row.scored_on)
        path = dest / "predictions.csv"
        ids = pd.read_csv(path, usecols=[0], dtype=str, keep_default_na=False).iloc[:, 0]
        if ids.duplicated().any() or len(ids) != row.cells or ids.str.strip().eq("").any():
            raise ValueError(f"Incomplete or ambiguous test IDs for {key}")
        if row.variant in variants and row.seed in seeds:
            group = (row.cell_type, row.scored_on)
            roster = frozenset(ids)
            if tests.setdefault(group, roster) != roster:
                raise ValueError(f"Different test cells for {key} in {group}")
        record["tests"][row.scored_on] = {"predictions_sha256": _digest(path), "ids": ids.tolist()}
    manifest = {"format": 1, "planned_seeds": list(seeds), "settings": variants, "fits": fits}
    (folder / "panel-manifest.json").write_text(
        json.dumps(manifest, allow_nan=False), encoding="utf8"
    )
    return report
