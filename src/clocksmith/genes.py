"""Sample-level expression contrasts and comparisons of ranked gene lists."""

from __future__ import annotations

import itertools
import logging
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, stats

from .data.io import read_table
from .data.prepare import target_values
from .data.quality import check_subject_samples, checked_ids, require_ids
from .errors import DataError
from .files import IMPORTANCE_FILE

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


def gene_overlap(left: set[str], right: set[str], *, universe: set[str]) -> dict[str, Any]:
    """One-sided Fisher enrichment with an explicit tested gene universe."""
    if not universe or not (left | right) <= universe:
        raise DataError("The gene universe must include all genes in both sets")
    shared = left & right
    table = [[len(shared), len(left - right)], [len(right - left), len(universe - (left | right))]]
    return {
        "universe": len(universe),
        "left_size": len(left),
        "right_size": len(right),
        "overlap": len(shared),
        "expected": len(left) * len(right) / len(universe),
        "fisher_p": float(stats.fisher_exact(table, alternative="greater").pvalue),
        "shared": sorted(shared),
    }


def _panel_ids(genes: Iterable[str]) -> pd.Index:
    if isinstance(genes, str | pd.DataFrame):
        raise DataError("Supply a collection of gene IDs, such as cells.var_names")
    names = list(genes)
    if any(not isinstance(g, str) or not g or g != g.strip() for g in names):
        raise DataError("Use nonempty text gene IDs without surrounding whitespace")
    index = pd.Index(names, dtype=object)
    if not index.is_unique:
        raise DataError("Resolve duplicate gene IDs before comparing panels")
    return index


def coefficient_coverage(
    coefficients: pd.Series | pd.DataFrame, available: Iterable[str]
) -> dict[str, Any]:
    """Check how much of a linear clock's coefficient weight a panel covers.

    Supply one row per gene and one column per fit on the same feature scale.
    Omit the intercept. Match measured gene IDs exactly, including measured
    zeros. Exclude columns that merely pad the assay to a common gene list.

    Count a gene if any fit gives it a nonzero coefficient. Sum absolute
    coefficients across fits before calculating the fraction on matched
    genes. Fits with larger total magnitude contribute more. Missing shares
    are fractions of the full coefficient weight, largest first.

    This describes the supplied equation. It cannot estimate a change in
    prediction, account for a different normalization or measure causality.
    """
    table = coefficients.to_frame() if isinstance(coefficients, pd.Series) else coefficients
    if not isinstance(table, pd.DataFrame) or table.empty or not table.columns.is_unique:
        raise DataError("Supply a gene-indexed coefficient table with distinct fit columns")
    genes = _panel_ids(table.index)
    panel = _panel_ids(available)
    if any(g.casefold() in {"intercept", "(intercept)"} for g in genes):
        raise DataError("Remove the intercept before checking coefficient coverage")
    if any(dtype.kind not in "iuf" for dtype in table.dtypes):
        raise DataError("Use real numeric coefficients")
    values = np.abs(table.to_numpy(dtype=float, na_value=np.nan))
    if not np.isfinite(values).all() or not values.any():
        raise DataError("Coefficients must be finite with at least one nonzero weight")
    # A common power of two prevents overflow without rounding each weight
    # before summation (e.g. a 9:1 split at a 90% coverage threshold).
    active = values.any(axis=1)
    exponent = int(np.frexp(values.max())[1])
    weights = np.ldexp(values[active], -exponent).sum(axis=1)
    shares = pd.Series(weights / weights.sum(), index=genes[active])
    present = shares.index.isin(panel)
    missing = shares[~present].sort_index().sort_values(ascending=False, kind="stable")
    return {
        "active_genes": len(shares),
        "matched_genes": int(present.sum()),
        "coverage": float(present.mean()),
        "coefficient_coverage": float(weights[present].sum() / weights.sum()),
        "missing_shares": missing.to_dict(),
    }


def gene_importance(
    value: str | Path | pd.Series | pd.DataFrame, *, nonnegative: bool = False
) -> pd.Series:
    """Return mean importance per gene, ranked by decreasing score then gene ID.

    Accept a run directory, a CSV file with the gene ID first, or a
    gene-indexed table or Series. Numeric columns represent model outputs.
    Set nonnegative=True to check each output before taking its mean.
    """
    if isinstance(value, str | Path):
        path = Path(value)
        # 'nan' is the FlyBase symbol for nanchung. Parse missing values only in scores.
        value = read_table(path / IMPORTANCE_FILE if path.is_dir() else path, text=True, sep=",")
    if isinstance(value, pd.DataFrame) and not value.columns.is_unique:
        raise DataError("Importance columns must be unique")
    try:
        value = value.astype(float)
    except (TypeError, ValueError) as exc:
        raise DataError("Importance values must be numeric and finite") from exc
    if not np.isfinite(value.to_numpy()).all():
        raise DataError("Importance values must be finite")
    if nonnegative and (value.to_numpy() < 0).any():
        raise DataError("Use nonnegative importance magnitudes for each output before averaging")
    scores = value.mean(axis=1) if isinstance(value, pd.DataFrame) else value
    if (
        scores.index.has_duplicates
        or scores.index.isna().any()
        or scores.index.astype(str).str.strip().isin([""]).any()
        or not np.isfinite(scores).all()
    ):
        raise DataError("Gene IDs must be unique and nonempty and importance values finite")
    scores = scores.rename(index=str)
    if not scores.index.equals(scores.index.str.strip()):
        raise DataError("Trim surrounding whitespace in gene IDs before ranking")
    if scores.index.has_duplicates:
        raise DataError("Gene IDs must be unique when read as text")
    return scores.sort_index().sort_values(ascending=False, kind="stable")


def compare_rankings(
    rankings: Mapping[str, str | Path | pd.Series | pd.DataFrame], *, top: int = 100
) -> pd.DataFrame:
    """Compare each pair of runs, gene-indexed importance tables or score Series.

    Restrict to genes measured by both models before selecting the top N.
    If a tie straddles the cutoff, supported is false and overlap and Fisher
    statistics are withheld. Spearman uses average ranks over all shared genes.
    Fisher p-values are unadjusted and assume exchangeable genes.
    """
    if len(rankings) < 2 or not isinstance(top, int) or top < 1:
        raise DataError("Provide at least two rankings and a positive top size")
    scores = {name: gene_importance(value) for name, value in rankings.items()}
    rows = []
    for left, right in itertools.combinations(scores, 2):
        a, b = scores[left].sort_index().align(scores[right], join="inner")
        if len(a) < top:
            raise DataError(f"Only {len(a)} common genes, fewer than top={top}")
        hits = [s.nlargest(top, keep="all") for s in (a, b)]
        supported = all(len(h) == top for h in hits)
        if supported:
            overlap = gene_overlap(set(hits[0].index), set(hits[1].index), universe=set(a.index))
        else:
            overlap = {
                "universe": len(a),
                "left_size": top,
                "right_size": top,
                "overlap": np.nan,
                "expected": np.nan,
                "fisher_p": np.nan,
                "shared": None,
            }
        rho = a.corr(b, method="spearman") if min(a.nunique(), b.nunique()) > 1 else np.nan
        rows.append(
            {"left": left, "right": right, "spearman": rho, "supported": supported, **overlap}
        )
    return pd.DataFrame(rows)


def ranking_sensitivity(
    rankings: Mapping[str, str | Path | pd.Series | pd.DataFrame],
    design: pd.DataFrame,
    *,
    top: int = 50,
) -> pd.DataFrame:
    """Compare runs differing in exactly one recorded factor on a common gene set.

    Index design by run name and include every factor that varied. Supply
    nonnegative magnitudes. Withhold overlap if zeros or a boundary tie would
    make membership arbitrary. Spearman correlations use average ranks.
    """
    if (
        not isinstance(top, int)
        or top < 1
        or len(rankings) < 2
        or design.empty
        or not design.index.is_unique
        or not design.columns.is_unique
        or set(design.index) != set(rankings)
        or design.isna().any().any()
        or design.duplicated().any()
    ):
        raise DataError("Give each run one distinct, complete design and a positive top size")
    scores = {name: gene_importance(value, nonnegative=True) for name, value in rankings.items()}
    common = sorted(set.intersection(*(set(s.index) for s in scores.values())))
    if len(common) < top:
        raise DataError(f"Only {len(common)} common genes, fewer than top={top}")
    aligned = {key: s.reindex(common) for key, s in scores.items()}
    rows = []
    for left, right in itertools.combinations(scores, 2):
        changes = design.columns[design.loc[left].to_numpy() != design.loc[right].to_numpy()]
        if len(changes) != 1:
            continue
        a, b = aligned[left], aligned[right]
        rho = a.corr(b, method="spearman") if min(a.nunique(), b.nunique()) > 1 else np.nan
        hits = [s.nlargest(top, keep="all") for s in (a, b)]
        supported = all(len(h) == top and h.min() > 0 for h in hits)
        overlap = len(hits[0].index.intersection(hits[1].index)) if supported else np.nan
        rows.append(
            {
                "left": left,
                "right": right,
                "factor": changes[0],
                "common": len(common),
                "left_genes": len(scores[left]),
                "right_genes": len(scores[right]),
                "top": top,
                "supported": supported,
                "shared": overlap,
                "jaccard": overlap / (2 * top - overlap),
                "spearman": rho,
            }
        )
    if not rows:
        raise DataError("No matched pairs differ in only one recorded factor")
    return pd.DataFrame(rows)


def _panel_ranks(scores: pd.Series, top: int, name: str) -> pd.Series:
    """Avoid selecting tied genes by spelling, including zero-weight padding."""
    if len(scores) > 1 and scores.eq(scores.iloc[0]).all():
        raise DataError(f"No variation in importance for {name} on the common genes")
    if len(scores.nlargest(top, keep="all")) > top:
        raise DataError(
            f"Tie at the top-{top} boundary in {name}. "
            "Choose a cutoff that keeps tied genes together."
        )
    return scores.rank(ascending=False, method="average")


def ranking_stability(
    rankings: Mapping[str, str | Path | pd.Series | pd.DataFrame],
    *,
    top: int = 100,
    reference: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Count top-N appearances across fits, optionally flagging a reference gene list.

    Rank genes present in every input. Ties receive the average rank. Choose
    a cutoff that keeps tied genes together in every fit. Use
    the same probe and background across seeds to isolate training variability.
    Rows cover the common universe, including genes with zero appearances.
    A reference list only annotates the result and cannot restrict the rankings.
    """
    if len(rankings) < 2 or not isinstance(top, int) or top < 1:
        raise DataError("Provide at least two rankings and a positive integer top size")
    scores = {name: gene_importance(value) for name, value in rankings.items()}
    common = set.intersection(*(set(s.index) for s in scores.values()))
    if len(common) < top:
        raise DataError(f"Only {len(common)} common genes, fewer than top={top}")
    ranks = {}
    for name, series in scores.items():
        shared = series[series.index.isin(common)]
        ranks[f"rank_{name}"] = _panel_ranks(shared, top, name)
    table = pd.DataFrame(ranks).sort_index().rename_axis("gene")
    appearances = table.le(top).sum(axis=1)
    result = table.assign(
        top_count=appearances,
        top_fraction=appearances / len(scores),
        mean_rank=table.mean(axis=1),
        best_rank=table.min(axis=1),
        worst_rank=table.max(axis=1),
    )
    if reference is not None:
        if isinstance(reference, str):
            raise DataError("Supply a list of reference gene IDs")
        ids = pd.Index(reference)
        if ids.hasnans or not len(ids) or ids.astype(str).str.strip().isin([""]).any():
            raise DataError("Reference gene IDs must be nonempty")
        ids = ids.astype(str)
        if not ids.is_unique:
            raise DataError("Reference gene IDs must be unique")
        missing = ids.difference(result.index)
        if len(missing):
            raise DataError(
                f"{len(missing)} reference genes outside the common set, including {missing[0]!r}"
            )
        result["in_reference"] = result.index.isin(ids)
    return result.sort_values("mean_rank", kind="stable")
