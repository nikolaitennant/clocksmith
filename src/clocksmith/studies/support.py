"""Describe how far sample-level inputs extend beyond the training measurements."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy import sparse

from ..data.quality import checked_ids
from ..errors import DataError
from .plan import Plan

Block = tuple[np.ndarray, np.ndarray, np.ndarray]


def _summarise(blocks: Iterable[Block], samples: pd.Index) -> pd.DataFrame:
    out = pd.DataFrame(index=samples)
    out["outside"] = out["newly_variable"] = 0
    out["constant_example"] = out["feature"] = pd.Series(index=samples, dtype=object)
    out[["max_abs_z", "value", "train_min", "train_max", "train_sd"]] = np.nan
    count = 0
    for train, test, names in blocks:
        if not np.isfinite(train).all() or not np.isfinite(test).all():
            raise DataError("Feature support requires finite measurements")
        low, high = train.min(0), train.max(0)
        # Pooling identical values over different numbers of cells adds roundoff.
        tolerance = 1e-10 * np.maximum(np.abs(low), np.abs(high))
        beyond = (test < low - tolerance) | (test > high + tolerance)
        constant = high - low <= tolerance
        changed = beyond & constant
        first = changed.any(1) & out.constant_example.isna().to_numpy()
        out.loc[first, "constant_example"] = names[changed[first].argmax(1)]
        out["outside"] += beyond.sum(1)
        out["newly_variable"] += changed.sum(1)
        count += len(names)
        # A training constant has no finite standardised distance.
        sd = train.std(0)
        varying = (~constant) & (sd > 0)
        if not varying.any():
            continue
        z = np.abs(test - train.mean(0))
        z[:, ~varying] = -1
        z[:, varying] /= sd[varying]
        idx = z.argmax(1)
        best = z.max(1)
        use = best > out.max_abs_z.fillna(-1).to_numpy()
        out.loc[use, "feature"] = names[idx[use]]
        out.loc[use, "max_abs_z"] = best[use]
        out.loc[use, "value"] = test[use, idx[use]]
        for key, vec in (("train_min", low), ("train_max", high), ("train_sd", sd)):
            out.loc[use, key] = vec[idx[use]]
    out["features"] = count
    out["outside_fraction"] = out.outside / count
    return out


def feature_support(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Compare independent samples on the same scale with the same feature set.

    Use explicit row IDs and features as columns. Columns are matched by name.
    The maximum absolute z-score uses training population SD, excluding constants.
    Ignore roundoff within 1e-10 of the largest absolute training value per feature.
    These marginal ranges do not give probabilities of being an outlier.
    """
    ids = checked_ids(pd.Series([*train.index, *test.index], dtype=object))
    if len(train) < 2 or test.empty or not ids.is_unique:
        raise DataError("Require disjoint sample IDs, two training rows and held-out data")
    a, b = (checked_ids(df.columns.to_series(), "feature names") for df in (train, test))
    if not a.is_unique or not b.is_unique or set(a) != set(b) or set(train) != set(test):
        raise DataError("Match unique feature names before assessing support")
    columns = train.columns.to_numpy()[np.argsort(a.to_numpy())]
    size = max(1, 1_000_000 // len(ids))
    blocks = (columns[i : i + size] for i in range(0, len(columns), size))
    return _summarise(
        ((train[n].to_numpy(float), test[n].to_numpy(float), n) for n in blocks), test.index
    )


def training_ranges(plan: Plan, units: pd.DataFrame) -> pd.DataFrame:
    """Flag observations and estimates beyond the training ages for their own fold."""
    s = plan.study
    assert s.sample is not None
    obs = s.cells.obs
    ages = pd.to_numeric(obs[s.age]).groupby(obs[s.sample].astype(str)).first()
    bounds = {}
    for fold in plan.folds:
        train = ages.loc[list(fold.train)]
        limits = (train.min(), train.max())
        bounds.update(dict.fromkeys(fold.test, limits))
    ranges = pd.DataFrame.from_dict(
        bounds, orient="index", columns=["training_min", "training_max"]
    )
    out = units.join(ranges)
    for key in ("estimate", "observed", "panel_estimate"):
        if key in out:
            out[f"{key}_outside"] = ~pd.to_numeric(out[key]).between(
                out.training_min, out.training_max
            )
    return out


def study_support(p: Plan) -> pd.DataFrame:
    """Audit sample means of the supplied matrix, before model-specific transforms."""
    s = p.study
    ids = s.cells.obs[s.sample].astype(str)
    names = pd.Index(sorted(ids.unique()), name="sample")
    ix = names.get_indexer(ids)
    weight = 1.0 / np.bincount(ix)[ix]
    pool = sparse.csr_matrix((weight, (ix, np.arange(len(ix)))), shape=(len(names), len(ids)))
    matrix = pool @ s.cells.X
    columns = s.cells.var_names.to_numpy()
    size = max(1, 1_000_000 // len(names))

    def blocks(train: np.ndarray, test: np.ndarray) -> Iterable[Block]:
        for i in range(0, len(columns), size):
            x = matrix[:, i : i + size]
            values = (
                x.toarray()
                if isinstance(x, sparse.csr_matrix | sparse.csr_array)
                else np.asarray(x)
            )
            yield values[train], values[test], columns[i : i + size]

    results = []
    for fold in p.folds:
        train, test = names.get_indexer(fold.train), names.get_indexer(fold.test)
        if (train < 0).any() or (test < 0).any():
            raise DataError("Fold contains an unknown sample")
        frame = _summarise(blocks(train, test), names[test])
        frame["fold"] = fold.number
        results.append(frame)
    return pd.concat(results)
