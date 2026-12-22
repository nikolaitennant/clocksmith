"""Strict alignment, fixed-weight prediction pooling and sample-aware metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ..errors import DataError
from ..evaluation import expected_value


def probability_columns(table: pd.DataFrame) -> list[str]:
    """Return the declared class order."""
    return [str(c) for c in table if str(c).startswith("probability_")]


def combine(
    tables: Sequence[pd.DataFrame],
    target: str,
    weights: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Align all observations and class columns before averaging."""
    if not tables or tables[0].empty:
        raise DataError("Need at least one nonempty prediction table")
    first = tables[0]
    columns = probability_columns(first)
    labels = tuple(c.removeprefix("probability_") for c in columns)
    if columns and (len(columns) < 2 or "" in labels):
        raise DataError("Use one probability column per named class")
    w = np.ones(len(tables)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (len(tables),) or not np.isfinite(w).all() or (w <= 0).any():
        raise DataError("Supply one positive finite weight per component")
    w = w / w.sum()
    mean = np.zeros((len(first), len(columns) or 1))
    square = np.zeros_like(mean)
    for scale, t in zip(w, tables, strict=True):
        if (
            not t.index.is_unique
            or t.index.hasnans
            or not t.columns.is_unique
            or not t.index.sort_values().equals(first.index.sort_values())
        ):
            raise DataError("Predictions need unique, identical observation IDs and unique columns")
        if set(columns) != set(probability_columns(t)) or (not columns and "predicted" not in t):
            raise DataError("Cannot mix targets, class labels, regression and probabilities")
        values = t.loc[first.index, columns or ["predicted"]].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise DataError("Missing or nonfinite predictions")
        if columns and (
            (values < 0).any()
            or (values > 1).any()
            or not np.allclose(values.sum(axis=1), 1, atol=1e-5)
        ):
            raise DataError("Class probabilities must be in [0, 1] and sum to one")
        mean += scale * values
        square += scale * values**2
    out = first.copy()
    if columns:
        out[columns] = mean
        out["predicted"] = np.asarray(labels)[mean.argmax(axis=1)]
        expected = expected_value(mean, labels)
        if expected is not None:
            out[f"expected_{target}"] = expected
    else:
        out["predicted"] = mean[:, 0]
    if len(tables) > 1:
        out["disagreement"] = np.sqrt((square - mean**2).clip(min=0).mean(axis=1))
    return out


def sample_scores(table: pd.DataFrame, target: str, sample: str) -> pd.DataFrame:
    """Compute per-sample accuracy and errors of mean age estimates."""
    if any(c not in table or table[c].isna().any() for c in (sample, target)):
        raise DataError("Scoring requires complete target and sample columns")
    key = table[sample].astype(str)
    y = table[target].astype(str)
    if y.groupby(key).nunique().ne(1).any():
        raise DataError("Scoring requires a single true age per independent sample")
    scores = pd.DataFrame({"cells": key.groupby(key).size(), "observed": y.groupby(key).first()})
    columns = probability_columns(table)
    if columns:
        scores["accuracy"] = table.predicted.astype(str).eq(y).groupby(key).mean()
    value = f"expected_{target}" if columns else "predicted"
    if value in table:
        scores["estimate"] = table[value].groupby(key).mean()
        scores["error"] = scores.estimate - pd.to_numeric(scores.observed)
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
        if not set(y) <= set(labels):
            raise DataError("Observed age classes outside the trained label set")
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
