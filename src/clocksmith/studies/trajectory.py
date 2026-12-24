"""Describe RNA abundance over age with one observation per independent sample."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from ..data.checks import _batch_warning
from ..data.prepare import target_values
from ..data.quality import check_subject_samples
from ..errors import DataError
from .inputs import pseudobulk
from .study import Study

# Equal means can differ by a few floating point steps when sample counts differ.
# This is a numerical tolerance on log2(1 + CPM), not a minimum biological effect.
_LOG_CPM_ATOL = 1e-12


@dataclass(frozen=True)
class AgeTrajectory:
    """Sample log counts, age means, gene trends and the exact sample selection.

    Rows of expression are samples. Means give each sample equal weight within
    age. The effect is the last mean minus the first. Rho gives each age equal
    weight. Neither is a measure of prediction error.
    """

    samples: pd.DataFrame
    expression: pd.DataFrame
    means: pd.DataFrame
    genes: pd.DataFrame
    mapping: pd.DataFrame
    units: str
    settings: dict[str, Any]
    warnings: tuple[str, ...]

    def leave_one_out(self, genes: Sequence[str]) -> pd.DataFrame:
        """Recompute endpoint differences after omitting each endpoint sample.

        Preserve the original age window. Missing estimates indicate that an
        endpoint would disappear, in which case switching to another age would
        change the question. Intermediate samples never enter this contrast.
        """
        if isinstance(genes, str) or not len(genes) or not set(genes) <= set(self.genes.index):
            raise DataError("Choose a nonempty list of genes measured in this study")
        selected = self.expression.loc[:, list(genes)]
        rows = []
        first, last = self.means.index[[0, -1]]
        for age, other, sign in ((first, last, -1), (last, first, 1)):
            group = selected.loc[self.samples.age.eq(age)]
            baseline = self.means.loc[other, list(genes)]
            if len(group) == 1:
                rows.append(group * np.nan)
            else:
                rest = group.rsub(group.sum(), axis="columns") / (len(group) - 1)
                rows.append(sign * (rest - baseline))
        effects = pd.concat(rows).rename_axis("omitted_sample")
        return effects.mask(effects.abs() <= _LOG_CPM_ATOL, 0.0)


def _features(study: Study, gene_id: str | None) -> pd.DataFrame:
    var = study.cells.var
    if gene_id is not None and gene_id not in var:
        raise DataError(f"Missing gene ID column {gene_id!r} in .var")
    ids = var.index.to_series() if gene_id is None else var[gene_id]
    labels = ids.astype("string").fillna("")
    missing = labels.str.strip().eq("")
    if ((labels != labels.str.strip()) & ~missing).any():
        raise DataError("Trim surrounding whitespace in gene IDs before matching")
    table = pd.DataFrame({"gene": labels, "status": "unique"}, index=var.index)
    table.loc[labels.duplicated(keep=False), "status"] = "ambiguous"
    table.loc[missing, "status"] = "missing"
    if not table.status.eq("unique").any():
        raise DataError("No unique annotated gene IDs remain")
    return table.rename_axis("feature")


def _select(
    study: Study, sample: str, subset: Mapping[str, str], ages: Sequence[float] | None
) -> np.ndarray:
    cells = study.cells
    ids = target_values(cells, sample)
    for column in (study.age, study.sex):
        if column and target_values(cells, column).groupby(ids).nunique().gt(1).any():
            raise DataError(f"Multiple {column!r} values within a sample. Check sample IDs.")
    mask = np.ones(cells.n_obs, dtype=bool)
    for column, value in subset.items():
        mask &= target_values(cells, column).eq(str(value)).to_numpy(dtype=bool)
    age = pd.to_numeric(cells.obs[study.age], errors="coerce")
    if not np.isfinite(age[mask].to_numpy(dtype=float)).all():
        raise DataError("Age trajectories require finite numeric ages")
    if ages is not None:
        mask &= age.isin(ages).to_numpy(dtype=bool)
    if not mask.any():
        raise DataError("No samples match the requested subset and ages")
    return mask


def _age_ranks(means: pd.DataFrame) -> np.ndarray:
    """Give numerically tied means their average rank within each gene."""
    values = means.to_numpy(dtype=float)
    order = np.argsort(values, axis=0)
    ordered = np.take_along_axis(values, order, axis=0)
    # Anchor a tie to the smallest value in it so that small steps cannot
    # chain together and erase a larger trend. Leave the original means intact.
    for i in range(1, len(ordered)):
        tied = ordered[i] - ordered[i - 1] <= _LOG_CPM_ATOL
        ordered[i, tied] = ordered[i - 1, tied]
    aligned = np.empty_like(values)
    np.put_along_axis(aligned, order, ordered, axis=0)
    return pd.DataFrame(aligned).rank(axis=0).to_numpy(dtype=float)


def _trends(means: pd.DataFrame) -> pd.DataFrame:
    ranks = _age_ranks(means)
    ranks = ranks - ranks.mean(axis=0)
    order = np.arange(len(means), dtype=float)
    order -= order.mean()
    scale = np.linalg.norm(order) * np.linalg.norm(ranks, axis=0)
    rho = np.divide(order @ ranks, scale, out=np.zeros_like(scale), where=scale > 0)
    effect = means.iloc[-1] - means.iloc[0]
    steps = means.diff().iloc[1:]
    steps = steps.mask(steps.abs() <= _LOG_CPM_ATOL, 0.0)
    return pd.DataFrame(
        {
            "effect": effect.mask(effect.abs() <= _LOG_CPM_ATOL, 0.0),
            "rho": rho,
            "reversal": steps.gt(0).any() & steps.lt(0).any(),
            "detected": means.gt(0).any(),
            "endpoint_detected": means.iloc[[0, -1]].gt(0).any(),
        }
    )


def age_trajectory(
    study: Study,
    *,
    subset: Mapping[str, str] | None = None,
    ages: Sequence[float] | None = None,
    gene_id: str | None = None,
    min_cells: int = 1,
) -> AgeTrajectory:
    """Sum raw counts by sample, then compare means of log2(1 + counts per million).

    Supply a raw study with numeric ages and explicit units. Use subset for an
    exact match on observation labels such as sex or cell type. Ages are an
    optional list of exact time points. Each requested age must survive filtering.

    Depth includes all input genes, even those without a unique canonical ID in
    the optional .var column gene_id. Only unique IDs enter the result. Constant
    measured genes contribute zero to the signed trend score. A reversal means
    that age means contain both an increase and a decrease, without a test of
    significance. Differences up to 1e-12 log2(1 + CPM) are treated as
    numerical ties. Sample IDs must represent the units of replication. A
    known subject cannot contribute multiple retained samples, even at
    different ages. This summary assumes independent subjects.
    """
    if not study.sample or study.recipe != "raw" or study.units in ("", "unspecified"):
        raise DataError("Trajectories require raw counts, sample IDs and explicit age units")
    if study.aggregation:
        raise DataError("Use the original study so min_cells counts the original observations")
    if not isinstance(min_cells, int) or min_cells < 1 or isinstance(ages, str):
        raise DataError("Provide a positive min_cells and a sequence of numeric ages")
    selection = dict(subset or {})
    keep = _select(study, study.sample, selection, ages)
    cells = study.cells[keep]
    group = target_values(cells, study.sample)
    sizes = group.value_counts()
    bulk = pseudobulk(cells, sample=study.sample, keep=[study.age], min_cells=min_cells)
    sample = pd.Index(bulk.obs[study.sample].astype(str), name="sample")
    retained = group.isin(sample)
    check_subject_samples(cells.obs.loc[retained], study.sample)
    age = pd.to_numeric(bulk.obs[study.age]).to_numpy(dtype=float)
    if ages is not None and set(age) != set(ages):
        raise DataError("At least one requested age is absent after selection")
    if len(np.unique(age)) != pd.to_numeric(cells.obs[study.age]).nunique():
        raise DataError("min_cells removed an entire age. Choose the intended window explicitly.")
    if len(np.unique(age)) < 2:
        raise DataError("At least two distinct ages are required")
    counts = sparse.csr_matrix(bulk.X)
    depth = np.asarray(counts.sum(axis=1)).ravel()
    if (depth <= 0).any():
        raise DataError("A retained sample has zero total counts")
    samples = pd.DataFrame(
        {"age": age, "cells": sizes.loc[sample].to_numpy(), "depth": depth}, index=sample
    )
    mapping = _features(study, gene_id)
    valid = mapping.status.eq("unique")
    expression = pd.DataFrame(
        np.log2(1 + 1e6 * counts[:, valid.to_numpy()].toarray() / depth[:, None]),
        index=sample,
        columns=pd.Index(mapping.loc[valid, "gene"].astype(str), name="gene"),
    )
    means = expression.groupby(samples.age, sort=True).mean()
    warnings = list(study.check.warnings)
    if len(sizes) > len(samples):
        warnings.append(f"{len(sizes) - len(samples)} samples fell below min_cells={min_cells}.")
    if not valid.all():
        warnings.append(f"Excluded {int((~valid).sum())} unmapped or ambiguous features.")
    if samples.age.value_counts().min() == 1:
        warnings.append("At least one age has only one sample. Treat trends as descriptive.")
    if study.batch:
        _batch_warning(
            target_values(cells, study.age)[retained],
            target_values(cells, study.batch)[retained],
            warnings,
        )
    settings = {
        "subset": selection,
        "sample": study.sample,
        "age": study.age,
        "units": study.units,
        "gene_id": gene_id,
        "min_cells": min_cells,
        "log_cpm_tolerance": _LOG_CPM_ATOL,
        "ages": means.index.tolist(),
        "excluded_samples": sizes.index.difference(sample).tolist(),
    }
    return AgeTrajectory(
        samples,
        expression,
        means,
        _trends(means),
        mapping,
        study.units,
        settings,
        tuple(dict.fromkeys(warnings)),
    )
