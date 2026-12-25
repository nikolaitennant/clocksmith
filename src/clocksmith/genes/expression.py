"""Sample-level expression contrasts and descriptive cell-level screens."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, cast

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, stats

from ..data.prepare import target_values
from ..data.quality import check_subject_samples, checked_ids, require_ids
from ..errors import DataError

logger = logging.getLogger(__name__)


def _pseudobulk(cells: ad.AnnData, by: str, sample: str) -> tuple[np.ndarray, np.ndarray]:
    """Sum counts per sample, then compute log2(CPM + 1)."""
    if sample not in cells.obs:
        raise DataError(f"Missing sample column {sample!r}")
    ids = checked_ids(cells.obs[sample])
    check_subject_samples(cells.obs, sample)
    labels = target_values(cells, by).groupby(ids, sort=False)
    if (labels.min() != labels.max()).any():
        raise DataError(f"Each '{sample}' must belong to one '{by}' group. Check sample IDs.")
    codes, names = pd.factorize(ids, sort=False)
    n = cells.n_obs
    design = sparse.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(len(names), n))
    counts = cells.X
    values = (
        sparse.csr_matrix(cast(Any, counts)).data if sparse.issparse(counts) else np.asarray(counts)
    )
    if not np.isfinite(values).all() or (values < 0).any():
        raise DataError("Use finite nonnegative raw counts for differential expression")
    if np.issubdtype(values.dtype, np.floating) and (values != np.floor(values)).any():
        raise DataError("Pseudobulk requires raw integer counts. Check the selected layer.")
    sums = design @ counts
    matrix = (
        sparse.csr_matrix(cast(Any, sums)).toarray() if sparse.issparse(sums) else np.asarray(sums)
    )
    size = matrix.sum(axis=1, keepdims=True)
    if (size <= 0).any():
        raise DataError("At least one sample has no counts")
    return np.log2(1 + matrix * (1e6 / size)), labels.first().reindex(names).to_numpy()


def _welch(case: np.ndarray, control: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.full(case.shape[1], np.nan)
    q = p.copy()
    if min(len(case), len(control)) < 2:
        logger.warning("Only one sample in a group. Showing effects without p-values.")
        return p, q
    variable = (np.ptp(case, axis=0) > 0) | (np.ptp(control, axis=0) > 0)
    if variable.any():
        p[variable] = stats.ttest_ind(
            case[:, variable], control[:, variable], equal_var=False
        ).pvalue
        valid = np.isfinite(p)
        if valid.any():
            q[valid] = stats.false_discovery_control(p[valid], method="bh")
    return p, q


def differential_expression(
    data: ad.AnnData | str | Path,
    *,
    by: str,
    reference: str,
    sample: str | None = None,
    layer: str | None = None,
    cell_level: bool = False,
) -> pd.DataFrame:
    """Compare each group with a reference in a single matched stratum.

    Use independent donors or animals for sample. Technical libraries from
    one donor must share a sample ID. Mean log2(CPM + 1)
    differences and two-sided Welch tests give each sample equal weight.
    BH adjustment is per contrast. This exploratory unpaired screen cannot
    adjust for covariates, repeated measures or confounding. With one sample
    in a group only the effect is returned and the p and q columns are NaN.

    Explicit cell_level=True reproduces a historical Scanpy Wilcoxon screen.
    Cells from one animal are correlated. Its p-values are descriptive only.
    """
    cells = ad.read_h5ad(data) if isinstance(data, str | Path) else data
    require_ids(cells)
    if layer is not None:
        if layer not in cells.layers:
            raise DataError(f"No expression layer {layer!r}")
        cells = ad.AnnData(cells.layers[layer], obs=cells.obs, var=cells.var)
    groups = target_values(cells, by)
    if reference not in set(groups) or groups.nunique() < 2:
        raise DataError("Need a reference and at least one comparison group")
    if cell_level:
        if sample:
            raise DataError("Choose a sample-level analysis or explicit cell_level=True")
        return _cell_screen(cells, by, reference)
    if not sample:
        raise DataError(
            "Give sample= for independent replicates. Cell counts are not sample sizes."
        )
    matrix, labels = _pseudobulk(cells, by, sample)
    control = matrix[labels == reference]
    tables = []
    for group in sorted(set(labels) - {reference}):
        treated = matrix[labels == group]
        p, q = _welch(treated, control)
        tables.append(
            pd.DataFrame(
                {
                    "gene": cells.var_names,
                    "group": group,
                    "reference": reference,
                    "samples": len(treated),
                    "reference_samples": len(control),
                    "delta_log2_cpm": treated.mean(axis=0) - control.mean(axis=0),
                    "p": p,
                    "q": q,
                    "method": "sample_welch",
                }
            )
        )
    return pd.concat(tables, ignore_index=True)


def _cell_screen(cells: ad.AnnData, by: str, reference: str) -> pd.DataFrame:
    import scanpy as sc

    logger.warning("Cell-level Wilcoxon treats cells as independent. No sample-level inference.")
    scratch = ad.AnnData(cells.X.copy(), obs=cells.obs[[by]].copy(), var=cells.var.copy())
    scratch.obs[by] = scratch.obs[by].astype(str).astype("category").cat.remove_unused_categories()
    sc.pp.normalize_total(scratch, target_sum=1e4)
    sc.pp.log1p(scratch)
    sc.tl.rank_genes_groups(scratch, by, reference=reference, method="wilcoxon", use_raw=False)
    frame: pd.DataFrame = sc.get.rank_genes_groups_df(scratch, group=None)
    if "group" not in frame:
        frame["group"] = next(iter(set(scratch.obs[by]) - {reference}))
    return frame.rename(columns={"names": "gene", "pvals": "p", "pvals_adj": "q"}).assign(
        reference=reference, method="cell_wilcoxon_descriptive"
    )
