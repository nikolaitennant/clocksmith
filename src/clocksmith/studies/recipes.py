"""Compare fixed model and preprocessing choices on the same held-out samples."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import Task
from ..errors import ConfigError, DataError
from .engine import Benchmark, run_plan
from .explanations import RecipeExplanations, explain_recipes
from .folds import Groups
from .plan import Models, Plan, plan
from .report.recipes import write_comparison
from .study import Recipe, Study, _transform
from .transfer.comparison import compare_clocks


@dataclass
class RecipeComparison:
    """Held-out scores, paired differences and the benchmark for each fixed recipe."""

    scores: pd.DataFrame
    benchmarks: dict[str, Benchmark]
    output: Path

    @property
    def grid(self) -> pd.DataFrame:
        """Show the primary score by model and preprocessing in the requested order."""
        scores = self.scores
        metric = scores["metric"].iloc[0]
        return scores.pivot_table(
            index="model", columns="preprocessing", values=metric, aggfunc="first", sort=False
        )

    def explain(
        self,
        *,
        per_sample: int = 1,
        subset: pd.Series | None = None,
        background: pd.Series | None = None,
        seed: int = 42,
    ) -> RecipeExplanations:
        """Compare SHAP gene rankings on the same observations for every fitted recipe.

        Draw per_sample observations per eligible sample in each test and training
        group. Pass an observation-indexed boolean Series as subset to restrict both
        panels. Pass a separate background mask to change only the training reference.
        Keep seed fixed across references to explain the same held-out observations.

        Requires the shap extra and original uncorrected inputs. Each sample counts
        equally. The result describes the component fits before prediction averaging.
        """
        return explain_recipes(self.benchmarks, per_sample, subset, background, seed)


def _with_transform(study: Study, recipe: Recipe) -> Study:
    # prepare keeps the audited counts intact. The parent records how to rebuild
    # a pooled study from those counts when the saved study.yaml is replayed.
    return replace(
        study,
        recipe=recipe,
        settings={**study.settings, **_transform(recipe)},
        decisions={**study.decisions, "preprocessing": recipe},
        parent=_with_transform(study.parent, recipe) if study.parent else None,
    )


def _studies(study: Study, preprocessing: Sequence[Recipe] | None) -> list[Study]:
    if not isinstance(study.units, str) or study.units.strip() in {"", "unspecified"}:
        raise DataError("Declare age units in prepare before comparing recipes")
    if preprocessing is None:
        return [study]
    if study.recipe in {"manual", "inspect"}:
        raise DataError("Changing preprocessing requires a study prepared from raw counts")
    if isinstance(preprocessing, str) or not preprocessing:
        raise ConfigError("Supply a list of preprocessing choices, such as ['log', 'raw']")
    if any(r not in ("auto", "log", "raw", "scvi") for r in preprocessing):
        raise ConfigError("Choose raw, log or scvi for count data")
    if len({"log" if r == "auto" else r for r in preprocessing}) != len(preprocessing):
        raise ConfigError("Choose distinct preprocessing methods. auto and log are equivalent.")
    if "scvi" in preprocessing and not study.batch:
        raise DataError("scVI requires a batch column in prepare")
    return [_with_transform(study, r) for r in preprocessing]


def _check_variants(queue: Plan, models: Models, settings: Mapping[str, Any]) -> None:
    """Catch inactive architecture settings and identical presets before any fit."""
    seen: dict[str, str] = {}
    sections = {"cnn", "mlp", "gene_cnn"}
    used = set()
    for label in queue.variants:
        if not isinstance(label, str) or not label.strip():
            raise ConfigError("Give each model a nonempty text label")
        config = queue.config(queue.folds[0], queue.seeds[0], label)
        family = config.model.name
        section = "mlp" if family == "gated_mlp" else family
        used.add(section)
        if isinstance(models, Mapping):
            for key in models[label]:
                prefix = key.split(".")[0]
                if prefix in sections and prefix != section:
                    raise ConfigError(f"{label} uses {family}, which ignores {key}")
        signature = json.dumps(config.to_dict(), sort_keys=True)
        if signature in seen:
            raise ConfigError(f"{seen[signature]} and {label} resolve to the same settings")
        seen[signature] = label
    for key in settings:
        if key.split(".")[0] in sections - used:
            raise ConfigError(f"No selected model uses {key}")


def _initialize(root: Path, plans: dict[str, Plan]) -> None:
    if len(plans) < 2:
        raise ConfigError("Choose at least two models or two preprocessing methods")
    # Each benchmark checks its own data fingerprint. Also lock the set and
    # order here so resuming cannot silently drop recipes or change the reference.
    manifest = {
        "reference": next(iter(plans)),
        "recipes": {name: p.recipe() for name, p in plans.items()},
    }
    text = json.dumps(manifest, indent=2, ensure_ascii=False)
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "comparison.json"
    if marker.exists():
        if marker.read_text("utf8") != text:
            raise DataError("Comparison changed. Choose a new output folder.")
    elif any(root.iterdir()):
        raise DataError("Choose an empty output folder for the comparison")
    else:
        marker.write_text(text, encoding="utf8")


def compare_recipes(
    study: Study,
    models: Models,
    *,
    preprocessing: Sequence[Recipe] | None = None,
    task: Task = "classification",
    folds: int | Groups | None = None,
    seeds: int | Sequence[int] = 1,
    split_seed: int = 42,
    complexity: str = "medium",
    settings: Mapping[str, Any] | None = None,
    correction: Mapping[str, Any] | None = None,
    device: str = "auto",
    output: str | Path = "results/comparison",
) -> RecipeComparison:
    """Test every specified model with each preprocessing choice on identical folds.

    Use the same model names or named settings as in plan. Omit preprocessing
    to keep the study transform, or give a list such as ["log", "raw"] for
    counts. The correction settings apply only to scVI fits. The first
    model with the first transform is the reference.
    Each recipe averages its seeds before scoring. Every sample counts once.

    Inspect result.grid for sample-level accuracy or mean absolute error and
    result.scores for paired differences from the reference. If these scores
    guide model selection, evaluate the choice on new data.
    """
    root = Path(output).resolve()
    plans: dict[str, Plan] = {}
    cohorts = _studies(study, preprocessing)
    if correction and all(s.recipe != "scvi" for s in cohorts):
        raise ConfigError("Correction settings require scvi preprocessing")
    for cohort in cohorts:
        queue = plan(
            cohort,
            models,
            task=task,
            folds=folds,
            seeds=seeds,
            split_seed=split_seed,
            complexity=complexity,
            settings=settings,
            correction=correction if cohort.recipe == "scvi" else None,
            device=device,
            ensemble=False,
        )
        if cohort.recipe == "scvi" and find_spec("scvi") is None:
            raise ConfigError("For scVI, install 'clocksmith[batch-correction]'")
        if not plans:
            _check_variants(queue, models, settings or {})
        folds = [f.test for f in queue.folds]
        for label, variant in queue.variants.items():
            plans[f"{cohort.recipe}/{label}"] = replace(
                queue,
                variants={label: variant},
                output=root / f"recipe-{len(plans) + 1}",
            )

    _initialize(root, plans)
    results = {name: run_plan(p) for name, p in plans.items()}
    scores = compare_clocks(results, reference=next(iter(plans)))
    scores.insert(0, "preprocessing", [p.study.recipe for p in plans.values()])
    scores.insert(1, "model", [next(iter(p.variants)) for p in plans.values()])
    comparison = RecipeComparison(scores, results, root)
    write_comparison(comparison)
    return comparison
