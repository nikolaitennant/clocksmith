"""Prepare the expression matrix and audit compatibility with a saved clock."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from ...batch_correction.frozen import TRANSFORM, required_genes
from ...data.prepare import Preprocessor
from ...data.quality import _blocks, check_subject_samples, checked_ids
from ...errors import DataError
from ...files import PREPROCESSOR_FILE
from ..inputs import Source, cell_quality, explicit_source, profile_counts, pseudobulk, read_data
from ..study import prediction_field, reject_predictions


def _empty_profiles(cells: ad.AnnData, genes: set[str], total_counts: pd.Series) -> tuple[int, int]:
    """Count empty rows before and after restricting the query to clock inputs."""
    empty = int(total_counts.eq(0).sum())
    matched = cells.var_names.isin(genes)
    if matched.all():
        return empty, empty
    aligned = sum(
        int(np.count_nonzero(np.diff(block.indptr) == 0)) for _, block in _blocks(cells[:, matched])
    )
    return empty, aligned


def check_roles(target: str, sample: str) -> None:
    """Keep observed labels, predictions and sample identifiers distinct."""
    if target == sample or prediction_field(target) or prediction_field(sample):
        raise DataError("Use separate metadata columns for observed ages and sample IDs")


def check_folds(table: pd.DataFrame, sample: str | None) -> None:
    """Identical fold columns can still split a donor across training and test."""
    for fold in ("clocksmith_fold", "fold"):
        if fold not in table:
            continue
        if table[fold].isna().any() or table[fold].astype(str).str.strip().eq("").any():
            raise DataError(f"Every sample must have a single complete {fold} label")
        if (
            sample is not None
            and table.groupby(table[sample], observed=True)[fold].nunique().gt(1).any()
        ):
            raise DataError(f"Every sample must have a single complete {fold} label")


def sample_overlap(samples: pd.Series, training: pd.Series) -> list[str]:
    """Catch integral IDs promoted to floats by a tabular reader, preserving text IDs."""
    observed = set(checked_ids(samples))
    known = set(checked_ids(training, "training sample IDs"))
    shared = observed & known
    # A CSV reader can turn donor 7 into 7.0. Only check alternative spellings
    # for numeric input. Explicit strings such as "007" stay distinct.
    for values, other in ((samples, known), (training, observed)):
        if not other:
            continue
        for value in values.unique():
            if isinstance(value, (int, np.integer)) or (
                isinstance(value, (float, np.floating)) and value.is_integer()
            ):
                integer = str(int(value))
                shared.update(other.intersection((integer, integer + ".0")))
    return sorted(shared)


def _development_overlap(obs: pd.DataFrame, key: str, card: dict[str, Any]) -> list[str]:
    """Look for training IDs under both the query key and the original sample key."""
    training = pd.Series(card["training_samples"], dtype=object)
    overlap = sample_overlap(obs[key], training)
    original = card.get("sample")
    if original and original != key and original in obs and len(training):
        return sorted(set(overlap).union(sample_overlap(obs[original], training)))
    return overlap


def pool_membership(
    obs: pd.DataFrame,
    profiles: pd.DataFrame,
    sample: str,
    by: Sequence[str],
    *,
    subject: str | None = None,
) -> str:
    """Identify retained cells and their group assignments regardless of cell order."""
    keys = [sample, *by]
    if profiles.n_cells.sum() < len(obs):
        kept = pd.MultiIndex.from_frame(profiles[keys])
        obs = obs.loc[pd.MultiIndex.from_frame(obs[keys]).isin(kept)]
    if subject and subject != sample and subject in obs:
        check_subject_samples(obs, sample, subject=subject)
    hashes = pd.util.hash_pandas_object(obs[keys].astype(str), index=True)
    return hashlib.sha256(np.sort(hashes.to_numpy(dtype="<u8")).tobytes()).hexdigest()


def _pooled_query(
    cells: ad.AnnData,
    card: dict[str, Any],
    sample: str,
    prepared: bool,
    keep: Sequence[str],
) -> tuple[ad.AnnData, dict[str, Any]]:
    """Apply the fitted grouping rule and count exclusions before discarding cells."""
    rule = card["aggregation"]
    minimum = rule["min_cells"]
    by = [card["cell_type"]] if rule["by_cell_type"] else []
    fields = [sample, *by]
    for name in fields:
        if name not in cells.obs:
            raise DataError(f"Pseudobulk requires the query column {name!r}")
        checked_ids(cells.obs[name], f"IDs in '{name}'")
    audit = {
        **rule,
        "preaggregated": prepared,
        "input_samples": None,
        "input_profiles": None,
        "input_cells": None,
        "excluded_cells": None,
    }
    if prepared:
        if cells.obs.duplicated(fields).any():
            raise DataError(
                f"aggregated=True requires one row per {fields}. Supply cells without it."
            )
        if minimum > 1 and "n_cells" not in cells.obs:
            raise DataError(f"Supply n_cells to verify the {minimum}-cell minimum.")
        if "n_cells" in cells.obs:
            profile_counts(cells.obs, "n_cells", minimum)
        return cells, audit
    target = [card["target"]] if card["target"] in cells.obs else []
    pooled = pseudobulk(cells, sample=sample, by=by, keep=[*target, *keep], min_cells=minimum)
    audit.update(
        input_samples=int(cells.obs[sample].nunique()),
        input_profiles=len(cells.obs[fields].drop_duplicates()),
        input_cells=cells.n_obs,
        excluded_cells=cells.n_obs - int(pooled.obs.n_cells.sum()),
        membership=pool_membership(cells.obs, pooled.obs, sample, by, subject=card.get("sample")),
    )
    return pooled, audit


def _features(runs: Sequence[Path], prep: list[Preprocessor]) -> tuple[set[str], bool]:
    genes = set().union(*(set(fit.genes) for fit in prep))
    portable = True
    for path, fit in zip(runs, prep, strict=True):
        if fit.layer:
            if (path / TRANSFORM).is_file():
                genes.update(required_genes(path))
            else:
                portable = False
    return genes, portable


def prepare_query(
    runs: Sequence[Path],
    data: dict[str, Any],
    source: Source,
    sample: str | None,
    details: Mapping[str, str],
    important: Sequence[str],
    reader: dict[str, Any],
) -> tuple[ad.AnnData, dict[str, Any]]:
    """Select and audit the source before any component makes predictions."""
    prepared = reader.pop("aggregated", False)
    keep = reader.pop("keep", ())
    if reader.get("layer") is None and data.get("layer") is not None:
        reader["layer"] = data["layer"]
    layer = reader.get("layer")
    cells = read_data(explicit_source(source, layer), **reader)
    reject_predictions(cells.obs)
    key = sample or data.get("sample")
    if sample is not None and sample not in cells.obs:
        raise DataError(f"Query sample column {sample!r} was not found.")
    overlap = []
    # Check the full incoming roster, including samples below the pooling minimum.
    if key is not None and key in cells.obs:
        check_roles(data["target"], key)
        check_folds(cells.obs, key)
        overlap = _development_overlap(cells.obs, key, data)
    aggregation = None
    if not isinstance(prepared, bool) or (prepared and not data.get("aggregation")):
        raise DataError("Use aggregated=True only with a pseudobulk clock and pooled rows.")
    if data.get("aggregation"):
        if not key or key not in cells.obs:
            raise DataError("Pseudobulk clock needs query sample identifiers")
        cells, aggregation = _pooled_query(cells, data, key, prepared, keep)
    if (prepared or not aggregation) and key and key in cells.obs and key != data.get("sample"):
        check_subject_samples(cells.obs, key, subject=data.get("sample"))
    check = _compatibility(runs, data, cells, key, details, important, overlap)
    check["layer"] = layer or "X"
    if aggregation is not None:
        if "membership" in aggregation:
            check["pool_membership"] = aggregation.pop("membership")
        else:
            check["warnings"].append(
                "Preaggregated profiles lack the original cell IDs. Verify pool membership."
            )
        check["aggregation"] = aggregation
        fields = ["n_cells"] if "n_cells" in cells.obs else []
        if aggregation["by_cell_type"]:
            fields.append(data["cell_type"])
        check["pooled_by"] = fields
        if aggregation["excluded_cells"]:
            check["warnings"].append(
                f"The {aggregation['min_cells']}-cell minimum excluded "
                f"{aggregation['excluded_cells']} cells before scoring."
            )
    return cells, check


def _compatibility(
    runs: Sequence[Path],
    data: dict[str, Any],
    cells: ad.AnnData,
    key: str | None,
    details: Mapping[str, str],
    important: Sequence[str],
    overlap: list[str],
) -> dict[str, Any]:
    prep = [Preprocessor.load(d / PREPROCESSOR_FILE) for d in runs]
    genes, portable = _features(runs, prep)
    missing = sorted(genes - set(cells.var_names))
    important = [important] if isinstance(important, str) else important
    age = data["target"]
    ages = pd.to_numeric(data["ages"], errors="coerce")
    outside = None
    if len(ages) and np.isfinite(ages).all() and age in cells.obs:
        query = pd.to_numeric(cells.obs[age], errors="coerce")
        outside = int((~query.between(min(ages), max(ages))).sum())
    mismatches = {
        k: [v, details[k]] for k, v in data["details"].items() if k in details and details[k] != v
    }
    warnings = []
    qc = cell_quality(cells, None, mito_prefix=None)
    empty, empty_aligned = _empty_profiles(cells, genes, qc.total_counts)
    if empty_aligned:
        warnings.append(f"{empty_aligned} rows have no expression in any matched clock gene.")
    fractional = bool(qc.fractional.any())
    incompatible = fractional and data["preprocessing"] in {"raw", "log", "auto"}
    if incompatible:
        warnings.append("Fractional values detected where the clock expects raw counts.")
    if not data.get("training_samples"):
        warnings.append("Training IDs unavailable. Check sample independence manually.")
    elif key is None or key not in cells.obs:
        warnings.append("Query sample IDs unavailable. Check sample independence manually.")
    if missing:
        warnings.append(
            f"{len(missing)} required genes are absent. Coverage alone cannot tell you "
            "how much predictions will change. If you have the original benchmark, "
            "run panel_sensitivity on the available genes before zero filling."
        )
    if overlap:
        warnings.append("Sample identifiers occur in the development cohort.")
    if mismatches:
        warnings.append("Study annotations differ. Check domain and feature identity.")
    if outside:
        warnings.append(f"{outside} rows lack age support or numeric labels.")
    if not portable:
        warnings.append("Missing frozen scVI transform. Refit this clock for raw queries.")
    elif any(fit.layer for fit in prep):
        incompatible = fractional
        warnings.append("Frozen scVI uses raw counts and requires the complete encoder gene set.")
    return {
        "rows": cells.n_obs,
        "samples": int(cells.obs[key].nunique()) if key in cells.obs else None,
        "required_genes": len(genes),
        "fractional_expression": fractional,
        "scale_mismatch": incompatible,
        "zero_profiles": empty,
        "zero_model_profiles": empty_aligned,
        "training_ages": data["ages"],
        "units": data["units"],
        "coverage": 1 - len(missing) / len(genes),
        "missing_genes": missing,
        "missing_important": sorted(set(missing) & set(important)),
        "overlap": overlap,
        "outside_age_support": outside,
        "mismatches": mismatches,
        "training": data["details"],
        "unverified_fields": sorted(set(data["details"]) - set(details)),
        "corrected": any(fit.layer for fit in prep),
        "portable": portable,
        "warnings": warnings,
    }
