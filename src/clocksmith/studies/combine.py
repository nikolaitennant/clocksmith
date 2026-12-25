"""Strict alignment, fixed-weight prediction pooling and sample-aware metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ..data.quality import checked_ids
from ..errors import DataError
from ..evaluation import expected_value
from ..utils.sorting import natural_key


def probability_columns(table: pd.DataFrame) -> list[str]:
    """Return the declared class order."""
    return [str(c) for c in table if str(c).startswith("probability_")]


def _values(table: pd.DataFrame, index: pd.Index, columns: list[str]) -> np.ndarray:
    """Read numeric predictions in reference order, checking each component before pooling."""
    selected = table.loc[index, columns or ["predicted"]]
    if any(dtype.kind in "bcmM" for dtype in selected.dtypes):
        raise DataError("Predictions must be real numbers")
    try:
        values = selected.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as exc:
        raise DataError("Predictions must be numeric") from exc
    if not np.isfinite(values).all():
        raise DataError("Missing or nonfinite predictions")
    if columns and (
        (values < 0).any()
        or (values > 1).any()
        or not np.allclose(values.sum(axis=1), 1, atol=1e-5)
    ):
        raise DataError("Class probabilities must be in [0, 1] and sum to one")
    return values


def _pooled_classes(tables: Sequence[pd.DataFrame]) -> list[str]:
    """Keep a shared tie priority, falling back to natural order if clocks disagree."""
    columns = probability_columns(tables[0])
    if any(probability_columns(t) != columns for t in tables[1:]):
        columns.sort(key=lambda c: (natural_key(c.removeprefix("probability_")), c))
    return columns


def combine(
    tables: Sequence[pd.DataFrame],
    target: str,
    weights: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Align all observations and class columns before averaging."""
    if not tables or tables[0].empty:
        raise DataError("Need at least one nonempty prediction table")
    first = tables[0]
    columns = _pooled_classes(tables)
    labels = tuple(c.removeprefix("probability_") for c in columns)
    if columns and (len(columns) < 2 or "" in labels):
        raise DataError("Use one probability column per named class")
    w = np.ones(len(tables)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (len(tables),) or not np.isfinite(w).all() or (w <= 0).any():
        raise DataError("Supply one positive finite weight per component")
    # Normalise in two steps so the sum of finite weights cannot overflow.
    w = w / w.max()
    w = w / w.sum()
    mean = np.zeros((len(first), len(columns) or 1))
    square = np.zeros_like(mean)
    for scale, t in zip(w, tables, strict=True):
        if (
            not t.index.is_unique
            or t.index.hasnans
            or not t.columns.is_unique
            or len(t) != len(first)
            or not first.index.isin(t.index).all()
        ):
            raise DataError("Predictions need unique, identical observation IDs and unique columns")
        if set(columns) != set(probability_columns(t)) or (not columns and "predicted" not in t):
            raise DataError("Cannot mix targets, class labels, regression and probabilities")
        values = _values(t, first.index, columns)
        mean += scale * values
        square += scale * values**2
    out = first.copy()
    if columns:
        out[columns] = mean
        # A subsequent comparison reads tie priority from the saved column order.
        order = iter(columns)
        out = out[[next(order) if c in columns else c for c in out]]
        out["predicted"] = np.asarray(labels)[mean.argmax(axis=1)]
    else:
        out["predicted"] = mean[:, 0]
    # Replace a numeric estimate in place to preserve the saved schema.
    expected = expected_value(mean, labels) if columns else None
    field = f"expected_{target}"
    if expected is not None:
        if not np.isfinite(expected).all():
            raise DataError("Expected ages must be finite")
        out[field] = expected
    elif field in out:
        del out[field]
    if len(tables) > 1:
        out["disagreement"] = np.sqrt((square - mean**2).clip(min=0).mean(axis=1))
    return out


def _check_readings(table: pd.DataFrame, target: str, columns: list[str]) -> None:
    """Recheck predictions that may have been edited in a notebook."""
    if (
        table.empty
        or not table.index.is_unique
        or table.index.hasnans
        or not table.columns.is_unique
        or "predicted" not in table
    ):
        raise DataError("Scoring needs predictions with unique observation IDs and columns")
    values = _values(table, table.index, columns)
    if not columns:
        return
    labels = tuple(c.removeprefix("probability_") for c in columns)
    calls = np.asarray(labels)[values.argmax(axis=1)]
    if table.predicted.isna().any() or not np.array_equal(table.predicted.astype(str), calls):
        raise DataError("Predicted classes disagree with their probabilities. Recompute the calls.")
    expected = expected_value(values, labels)
    field = f"expected_{target}"
    if expected is None:
        if field in table:
            raise DataError("Non-numeric classes cannot supply a probability-weighted age")
    elif field not in table or not np.allclose(
        pd.to_numeric(table[field], errors="coerce").to_numpy(dtype=float, na_value=np.nan),
        expected,
        rtol=1e-6,
        atol=1e-7,
    ):
        raise DataError("Expected ages disagree with class probabilities. Recompute the estimates.")


def sample_scores(table: pd.DataFrame, target: str, sample: str) -> pd.DataFrame:
    """Compute per-sample accuracy and errors of mean age estimates."""
    columns = probability_columns(table)
    _check_readings(table, target, columns)
    if any(c not in table or table[c].isna().any() for c in (sample, target)):
        raise DataError("Scoring requires complete target and sample columns")
    key = checked_ids(table[sample])
    # Keep native precision for regression. A round trip through a display
    # string can move an exact observation across an age boundary.
    y = table[target].astype(str) if columns else table[target]
    if y.groupby(key).nunique().ne(1).any():
        raise DataError("Scoring requires a single true age per independent sample")
    scores = pd.DataFrame({"cells": key.groupby(key).size(), "observed": y.groupby(key).first()})
    if columns:
        labels = {c.removeprefix("probability_") for c in columns}
        if not set(y) <= labels:
            raise DataError("Observed age classes outside the trained label set")
        scores["accuracy"] = table.predicted.astype(str).eq(y).groupby(key).mean()
    value = f"expected_{target}" if columns else "predicted"
    if value in table:
        if scores.observed.dtype.kind in "bcmM":
            raise DataError("Age errors require finite numeric targets")
        observed = pd.to_numeric(scores.observed, errors="coerce")
        if not np.isfinite(observed).all():
            raise DataError("Age errors require finite numeric targets")
        scores["estimate"] = table[value].groupby(key).mean()
        scores["error"] = scores.estimate - observed
        scores["mae"] = scores.error.abs()
    return scores


def score(table: pd.DataFrame, target: str, sample: str) -> dict[str, float]:
    """Calculate cell and equally weighted independent-unit outcomes."""
    units = sample_scores(table, target, sample)
    metrics: dict[str, float] = {}
    cols = probability_columns(table)
    if cols:
        y = table[target].astype(str)
        pred = table.predicted.astype(str)
        labels = [c.removeprefix("probability_") for c in cols]
        probs = table[cols].to_numpy(float)
        one_hot = y.to_numpy()[:, None] == np.asarray(labels)[None, :]
        metrics.update(
            accuracy=float(pred.eq(y).mean()),
            unit_accuracy=float(units.accuracy.mean()),
            macro_f1=float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
            brier=float(((probs - one_hot) ** 2).sum(axis=1).mean()),
        )
    if "mae" in units:
        estimates = table[f"expected_{target}" if cols else "predicted"]
        metrics.update(
            mae=float((estimates - pd.to_numeric(table[target])).abs().mean()),
            unit_mae=float(units.mae.mean()),
        )
    return metrics


def bootstrap(units: pd.DataFrame, *, seed: int = 42, repeats: int = 2000) -> pd.DataFrame:
    """Percentile intervals for held-out samples, conditional on fitted clocks."""
    rng = np.random.default_rng(seed)
    rows = []
    for col in ("accuracy", "mae"):
        if col in units:
            x = units[col].to_numpy(float)
            means = [rng.choice(x, size=len(x)).mean() for _ in range(repeats)]
            bounds = np.quantile(means, [0.025, 0.975]) if len(x) > 1 else [np.nan, np.nan]
            rows.append(
                {
                    "metric": "unit_" + col,
                    "estimate": x.mean(),
                    "lower": bounds[0],
                    "upper": bounds[1],
                    "samples": len(x),
                }
            )
    return pd.DataFrame(rows)


def bootstrap_deltas(deltas: pd.DataFrame, *, seed: int, repeats: int) -> pd.DataFrame:
    """Use identical resamples for all columns of a sample-by-clock table."""
    if len(deltas) < 2:
        return pd.DataFrame(np.nan, index=[0.025, 0.975], columns=deltas.columns)
    rng = np.random.default_rng(seed)
    x = deltas.to_numpy(float)
    draws = [x[rng.integers(len(x), size=len(x))].mean(axis=0) for _ in range(repeats)]
    return pd.DataFrame(draws, columns=deltas.columns).quantile([0.025, 0.975])
