"""Measure how much of a linear clock an assay covers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from ..errors import DataError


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
