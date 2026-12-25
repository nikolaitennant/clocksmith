"""Resolve the entire study queue before a single fit is started."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pandas as pd
import yaml

from ..config import Config, ModelName, Task
from ..data.genes import select_genes
from ..data.quality import profile_ids
from ..errors import ConfigError, DataError
from ..models.extensions import cnn_settings, study_model
from .folds import Fold, Groups, rotations
from .study import Study

Models = str | Sequence[str] | Mapping[str, Mapping[str, Any]]
WEIGHTS = Mapping[str, float]
MINIMIZE = {"mae", "unit_mae", "brier"}
# Keep historical "all" plans and their ensemble weights reproducible.
# In regression the original logistic entry already fits ordinary least squares.
NAMES = tuple(n for n in get_args(ModelName) if not n.startswith("custom") and n != "linear")
ALLOWED = {
    "training",
    "cnn",
    "gene_cnn",
    "mlp",
    "logistic",
    "random_forest",
    "xgboost",
    "model.name",
    "model.adapter",
    "model.options",
    "genes.annotation",
    "genes.types",
    "genes.include",
    "genes.version",
    "genes.shuffle",
    "genes.shuffle_seed",
}


def _variants(
    models: Models, task: Task, numeric: bool, complexity: str, settings: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    if isinstance(models, str):
        if models == "all":
            models = [
                n
                for n in NAMES
                if (n != "xgboost" or (sys.platform != "darwin" and find_spec("xgboost")))
                and (n != "ordinal" or (task == "classification" and numeric))
            ]
        else:
            models = [models]
    if len(set(models)) != len(models) or not models or "ensemble" in models:
        raise ConfigError("Choose unique model names. The name ensemble is reserved.")
    variants = {}
    for label in models:
        opts = {**settings, **(models[label] if isinstance(models, Mapping) else {})}
        for key in opts:
            if (
                key not in ALLOWED
                and key.split(".")[0] not in ALLOWED
                and not key.startswith("model.options.")
            ):
                raise ConfigError(
                    f"Study models cannot override {key}. Keep the cohort, split and "
                    "preprocessing fixed."
                )
        name = opts.get("model.name", label)
        opts.update(study_model(name))
        if name == "ordinal" and not numeric:
            raise DataError("Ordinal models need distinct numeric ages")
        if name == "cnn":
            opts = {**cnn_settings(complexity), **opts}
        variants[label] = opts
    if task == "regression" and {"linear", "logistic"} <= {
        v["model.name"] for v in variants.values()
    }:
        raise ConfigError(
            "In regression 'linear' and 'logistic' both fit ordinary least squares. "
            "Choose 'linear' once."
        )
    return variants


def _seeds(seeds: int | Sequence[int]) -> list[int]:
    values = (
        [42, 11, 1, 100, 999, *range(1000, 1000 + max(0, seeds - 5))][: max(0, seeds)]
        if isinstance(seeds, int)
        else list(seeds)
    )
    if (
        not values
        or len(set(values)) != len(values)
        or any(not isinstance(n, int) or not 0 <= n < 2**32 for n in values)
    ):
        raise ConfigError("Choose a positive seed count or distinct nonnegative integer seeds")
    return values


@dataclass
class Plan:
    """A validated, deterministic list of fits and comparison rules."""

    study: Study
    output: Path
    task: Task
    folds: list[Fold]
    variants: dict[str, dict[str, Any]]
    seeds: list[int]
    weights: dict[str, float]
    objective: str
    device: str
    details: dict[str, str]
    correction: dict[str, Any]
    permutations: int

    def config(self, fold: Fold, seed: int, label: str) -> Config:
        """Build the existing single-fit configuration, with immutable partitions."""
        name = f"fold-{fold.number}"
        if self.study.recipe == "scvi":
            name += f"-{seed}"
        return Config().with_overrides(
            {
                **self.study.settings,
                **self.variants[label],
                **{"batch_correction." + key: v for key, v in self.correction.items()},
                "model.task": self.task,
                "data.name": name,
                "seed": seed,
                "device": self.device,
                "output.root": str(self.output / "runs"),
                "holdout.group_by": self.study.sample,
                "holdout.test_groups": list(fold.test),
                "holdout.validation_groups": list(fold.validation),
                "evaluation.plots": False,
                "evaluation.baselines": False,
            }
        )

    def preview(self) -> dict[str, Any]:
        """Return cardinalities and size estimates without touching disk."""
        n, m = self.study.cells.shape
        fits = len(self.seeds) * len(self.folds) * len(self.variants)
        k = self.study.cells.obs[self.study.age].nunique() if self.task == "classification" else 1
        return {
            "cells": n,
            "genes": m,
            "samples": self.study.check.n_samples,
            "folds": len(self.folds),
            "seeds": self.seeds,
            "models": list(self.variants),
            "objective": self.objective,
            "ensemble": self.weights,
            "fits": fits,
            "correction_fits": len(self.seeds) * len(self.folds)
            if self.study.recipe == "scvi"
            else 0,
            "dense_float32_mib": round(n * m * 4 / 2**20, 2),
            "prediction_values_mib": round(n * k * 8 * (len(self.variants) + 1) / 2**20, 2),
            "warnings": [
                *self.study.check.warnings,
                *(self.study.parent.check.warnings if self.study.parent else ()),
            ],
            "corrected_layers_mib": round(n * m * 4 * len(self.seeds) * len(self.folds) / 2**20, 1)
            if self.study.recipe == "scvi"
            else 0,
        }

    def recipe(self) -> dict[str, Any]:
        """Save literal split IDs, variant definitions and effective sample order."""
        s = self.study
        return {
            "data": str(s.source) if s.source else None,
            "prepare": s.parent.decisions if s.parent else s.decisions,
            "bulk": s.aggregation,
            "benchmark": {
                "models": self.variants,
                "seeds": self.seeds,
                "folds": [list(f.test) for f in self.folds],
                "task": self.task,
                "device": self.device,
                "ensemble": self.weights or False,
                "objective": self.objective,
                "details": self.details,
                "correction": self.correction,
                "permutations": self.permutations,
                "output": str(self.output),
            },
        }

    def initialize(self) -> None:
        """Refuse to mix different observed cohorts, plans or feature identities."""
        recipe = self.recipe()
        text = yaml.safe_dump(json.loads(json.dumps(recipe)), sort_keys=False, allow_unicode=True)
        digest = hashlib.sha256(text.encode())
        if self.study.parent:
            digest.update(
                pd.util.hash_pandas_object(self.study.parent.audit, index=True).to_numpy().tobytes()
            )
        for frame in (self.study.cells.obs, self.study.cells.var, self.study.audit):
            digest.update(str(list(frame.columns)).encode())
            digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
        for key in profile_ids(self.study.cells):
            digest.update(key or bytes(16))
        path = self.output
        path.mkdir(parents=True, exist_ok=True)
        if (path / "transfer.json").exists():
            raise DataError("This folder contains a transfer report. Choose a new study folder.")
        if (path / "comparison.json").exists():
            raise DataError("This folder contains a recipe comparison. Choose a new study folder.")
        marker = path / "study.sha256"
        if marker.exists() and marker.read_text("utf8") != digest.hexdigest():
            raise DataError("Data, groups or settings changed. Choose a new study output folder.")
        if not marker.exists() and (path / "runs").exists():
            raise DataError("This folder contains unverified runs. Choose a new output folder.")
        marker.write_text(digest.hexdigest(), encoding="utf8")
        (path / "study.yaml").write_text(text, encoding="utf8")
        rows = [
            {"fold": f.number, "partition": key, "sample": u}
            for f in self.folds
            for key, group in asdict(f).items()
            if key != "number"
            for u in group
        ]
        pd.DataFrame(rows).to_csv(path / "splits.csv", index=False)


def plan(
    study: Study,
    models: Models = ("ridge", "mlp", "cnn"),
    *,
    task: Task = "classification",
    validation: str = "grouped",
    folds: int | Groups | None = None,
    seeds: int | Sequence[int] = 1,
    split_seed: int = 42,
    complexity: str = "medium",
    settings: Mapping[str, Any] | None = None,
    ensemble: bool | WEIGHTS = True,
    objective: str | None = None,
    output: str | Path = "results/study",
    device: str = "auto",
    details: Mapping[str, str] | None = None,
    correction: Mapping[str, Any] | None = None,
    permutations: int = 0,
) -> Plan:
    """Expand a grouped study into its model, seed and validation rotations."""
    if validation != "grouped":
        raise ConfigError("Study validation is grouped. Use train for a cell-level reproduction.")
    groups = rotations(study, task, folds, split_seed)
    ages = study.cells.obs[study.age].astype(str).unique()
    numeric = bool(np.isfinite(pd.to_numeric(ages, errors="coerce")).all())
    options = {"unit_mae", "mae"} if numeric else set()
    if task == "classification":
        options.update({"accuracy", "unit_accuracy", "macro_f1", "brier"})
    metric = objective or ("unit_mae" if task == "regression" else "unit_accuracy")
    if metric not in options:
        raise ConfigError(f"Choose a compatible validation objective in {sorted(options)}")
    variants = _variants(models, task, numeric, complexity, settings or {})
    weights = (
        dict(ensemble)
        if isinstance(ensemble, Mapping)
        else dict.fromkeys(variants, 1.0)
        if ensemble and len(variants) > 1
        else {}
    )
    if weights and (
        set(weights) != set(variants) or any(not np.isfinite(w) or w <= 0 for w in weights.values())
    ):
        raise ConfigError("Give every variant exactly one positive ensemble weight")
    if correction and (study.recipe != "scvi" or "batch_column" in correction):
        raise ConfigError("Use correction settings only for scVI and specify the batch in prepare")
    if permutations and not numeric:
        raise ConfigError("Sample age permutation requires numeric estimates")
    if not isinstance(permutations, int) or permutations < 0:
        raise ConfigError("Choose a nonnegative number of sample-level permutations")
    result = Plan(
        study,
        Path(output).resolve(),
        task,
        groups,
        variants,
        _seeds(seeds),
        weights,
        metric,
        device,
        dict(details or {}),
        dict(correction or {}),
        permutations,
    )
    for label in variants:
        config = result.config(groups[0], result.seeds[0], label)
        if config.genes.version:
            select_genes(study.cells.var_names, config.genes, var=study.cells.var)
    return result
