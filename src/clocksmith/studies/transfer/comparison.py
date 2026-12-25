"""Pair held-out observations and compare predictions across clocks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from ...data.quality import checked_ids
from ...errors import DataError
from ..combine import bootstrap_deltas, combine, probability_columns, sample_scores, score
from ..engine import Benchmark
from .predictions import TransferResult
from .query import check_folds, pool_membership


def _check_alignment(results: Sequence[TransferResult]) -> TransferResult:
    """Validate shared observations and their labels before pooling or comparing."""
    if not results:
        raise DataError("No components supplied")
    first = results[0]
    labels = (first.units, first.target, first.sample)
    for r in results:
        if (
            (r.units, r.target, r.sample) != labels
            or not isinstance(r.units, str)
            or r.units.strip() in {"", "unspecified"}
        ):
            raise DataError("Declare a common target, sample column and age units")
        table = r.predictions
        if isinstance(table.index, pd.RangeIndex):
            raise DataError("Set explicit observation IDs before pairing clocks")
        if (
            not table.index.is_unique
            or table.index.hasnans
            or not table.columns.is_unique
            or len(table) != len(first.predictions)
            or not first.predictions.index.isin(table.index).all()
        ):
            raise DataError("Predictions need unique, identical observation IDs and unique columns")
        checked_ids(table.index.to_series(), "observation IDs")
        if r.sample is not None:
            r._sample(None)
        if set(probability_columns(table)) != set(probability_columns(first.predictions)):
            raise DataError("Cannot mix targets, class labels, regression and probabilities")
        fields = [first.target, first.sample, "clocksmith_fold", "fold"]
        # Pooled row numbers can agree even when the underlying cell types differ.
        if first.compatibility.get("pooled_by") != r.compatibility.get("pooled_by"):
            raise DataError("Compare clocks with the same aggregation and cell type columns")
        pooled = first.compatibility.get("pooled_by", ())
        if not set(pooled).issubset(table):
            raise DataError("Missing pooling annotations. Keep the original profile columns.")
        fields.extend(pooled)
        for field_name in fields:
            if (
                field_name
                and (field_name in first.predictions or field_name in r.predictions)
                and (
                    field_name not in first.predictions
                    or field_name not in r.predictions
                    or not first.predictions[field_name].equals(
                        table[field_name].reindex(first.predictions.index)
                    )
                )
            ):
                raise DataError(f"Incompatible {field_name} annotations or fold membership")
        if first.compatibility.get("pool_membership") != r.compatibility.get("pool_membership"):
            raise DataError("Match the original cells and their pooling groups before comparison.")
    check_folds(first.predictions, first.sample)
    return first


def _comparison_input(result: TransferResult | Benchmark) -> TransferResult:
    """Read a grouped study's outer predictions, checking them against its plan."""
    if isinstance(result, TransferResult):
        return result
    if not isinstance(result, Benchmark):
        raise DataError("Pass a completed benchmark or a transfer result for each clock")
    plan = result.plan
    study = plan.study
    sample = study.sample
    table = result.predictions
    obs = study.cells.obs
    if (
        sample is None
        or not table.index.is_unique
        or not table.columns.is_unique
        or len(table) != len(obs)
        or not obs.index.isin(table.index).all()
        or not {sample, study.age, "clocksmith_fold", "clocksmith_model"} <= set(table)
    ):
        raise DataError("Compare the complete held-out predictions from each grouped study")
    pooled_by = []
    if study.aggregation:
        pooled_by.append("n_cells")
        if study.aggregation["by_cell_type"] and study.cell_type:
            pooled_by.append(study.cell_type)
    expected = obs.loc[table.index, [sample, study.age, *pooled_by]]
    for key in expected:
        if key not in table or not table[key].astype(str).equals(expected[key].astype(str)):
            raise DataError(f"Held-out {key} values differ from the study")
    classes = set()
    if plan.task == "classification":
        classes = {"probability_" + label for label in obs[study.age].astype(str).unique()}
    if classes != set(probability_columns(table)):
        raise DataError("Held-out probabilities differ from the planned task or age classes")
    folds = {unit: f.number for f in plan.folds for unit in f.test}
    if not table["clocksmith_fold"].equals(expected[sample].astype(str).map(folds)):
        raise DataError("Held-out predictions differ from the planned test folds")
    choices = result.choices
    allowed = set(plan.variants) | ({"ensemble"} if plan.weights else set())
    if (
        not {"fold", "selected"} <= set(choices)
        or not choices["fold"].is_unique
        or set(choices["fold"]) != set(folds.values())
        or not set(choices["selected"]) <= allowed
        or not table["clocksmith_model"].equals(
            table["clocksmith_fold"].map(choices.set_index("fold")["selected"])
        )
    ):
        raise DataError("Held-out predictions differ from the selected recipes")
    method = next(iter(plan.variants)) if len(plan.variants) == 1 else "validation selection"
    result_info: dict[str, Any] = {"pooled_by": pooled_by} if pooled_by else {}
    if pooled_by and study.parent is not None:
        result_info["pool_membership"] = pool_membership(
            study.parent.cells.obs, obs, sample, [key for key in pooled_by if key != "n_cells"]
        )
    return TransferResult(
        table, study.age, study.units, sample, f"Grouped test folds · {method}", result_info
    )


def compare_clocks(
    results: Mapping[str, TransferResult | Benchmark],
    *,
    reference: str,
    seed: int = 42,
    repeats: int = 2000,
) -> pd.DataFrame:
    """Compare clocks on identical held-out observations and samples.

    Supply one grouped benchmark per fixed recipe, or predictions for the
    same external cohort. A multi-model benchmark contributes the predictions
    of the validation winner in each fold. Its score measures model selection.

    The primary metric is accuracy per sample for classification and absolute
    error of each sample mean for regression. Delta is the equal-sample average
    of candidate minus reference. Positive favors higher accuracy and negative
    favors lower error. Intervals resample paired samples conditional on the fits.
    They assume independent samples and cannot validate training provenance.
    """
    if len(results) < 2 or reference not in results or repeats < 1:
        raise DataError("Choose at least two clocks, a named reference and positive repeats")
    inputs = {name: _comparison_input(result) for name, result in results.items()}
    base = _check_alignment([inputs[reference], *(v for k, v in inputs.items() if k != reference)])
    sample = base._sample(None)
    table = base.predictions
    columns = probability_columns(table)
    metric = "accuracy" if columns else "mae"
    direction = 1 if columns else -1
    paired = {}
    rows: dict[str, dict[str, Any]] = {}
    for name, result in inputs.items():
        if result.compatibility.get("overlap"):
            raise DataError(f"{name} contains samples used in training")
        # Recompute class calls in the reference label order, including exact ties.
        data = result.predictions.reindex(table.index)
        if columns:
            data = data[[c for c in data if c not in columns] + columns]
        clean = combine([data], base.target)
        scores = score(clean, base.target, sample)
        per_unit = sample_scores(clean, base.target, sample)[metric]
        if not np.isfinite(per_unit).all():
            raise DataError("Sample scores must be finite")
        paired[name] = per_unit
        worst = str((direction * per_unit).idxmin())
        rows[name] = dict(
            **scores,
            observations=len(clean),
            samples=len(per_unit),
            worst_sample=worst,
            worst_score=per_unit.loc[worst],
            metric="unit_" + metric,
            reference=reference,
            provenance=result.provenance,
        )
    differences = pd.DataFrame(paired).sub(paired[reference], axis=0)
    intervals = bootstrap_deltas(differences, seed=seed, repeats=repeats)
    for name in results:
        values = differences[name]
        rows[name].update(
            delta=values.mean(),
            lower=intervals[name].iloc[0],
            upper=intervals[name].iloc[1],
            wins=int((direction * values > 0).sum()),
            ties=int((values == 0).sum()),
            losses=int((direction * values < 0).sum()),
        )
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("clock")


def _component(result: TransferResult | Benchmark) -> TransferResult:
    reading = _comparison_input(result)
    if isinstance(result, Benchmark):
        # The fold winner identifies the fit, not the sample. Validate it against
        # the plan before removing it so the blend never inherits one winner.
        return replace(
            reading,
            predictions=reading.predictions.drop(columns="clocksmith_model"),
            provenance=f"{reading.provenance} ({result.plan.study.recipe})",
        )
    return reading


def ensemble(
    results: Sequence[TransferResult | Benchmark], weights: Sequence[float] | None = None
) -> TransferResult:
    """Average matched age estimates or class probabilities with fixed weights.

    Pass completed benchmarks on the same test folds or external predictions
    on the same observations. A benchmark contributes its held-out predictions,
    including any validation choices. Choose weights before using test scores.
    """
    components = [_component(result) for result in results]
    first = _check_alignment(components)
    # Pooling carries the first table's annotations into downstream contrasts.
    # Every component must agree, including on which annotations are present.
    base = first.predictions
    outputs = {"predicted", "disagreement", f"expected_{first.target}", *probability_columns(base)}
    for result in components[1:]:
        other = result.predictions
        for name in base.columns.union(other.columns, sort=False):
            if name in outputs:
                continue
            if (
                name not in base
                or name not in other
                or not base[name].equals(other[name].reindex(base.index))
            ):
                raise DataError(f"Incompatible ensemble annotation {name!r}. Align metadata by ID.")
    audit = first.compatibility.get("aggregation")
    if any(r.compatibility.get("aggregation") != audit for r in components):
        raise DataError("Ensemble inputs must agree on cell aggregation and retained profiles.")
    merged = combine([r.predictions for r in components], first.target, weights)
    check: dict[str, Any] = {
        "overlap": sorted({s for r in components for s in r.compatibility.get("overlap", [])})
    }
    if audit:
        check.update(aggregation=dict(audit), rows=len(base), samples=base[first.sample].nunique())
    if "pooled_by" in first.compatibility:
        check["pooled_by"] = list(first.compatibility["pooled_by"])
    if "pool_membership" in first.compatibility:
        check["pool_membership"] = first.compatibility["pool_membership"]
    return TransferResult(
        merged,
        first.target,
        first.units,
        first.sample,
        "Ensemble · " + " + ".join(r.provenance for r in components),
        compatibility=check,
    )
