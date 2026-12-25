"""Compare ranked genes on a common set of measured features."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..data.io import read_table
from ..errors import DataError
from ..files import IMPORTANCE_FILE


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
