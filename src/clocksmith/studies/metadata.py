"""Transparent nuisance baselines with one vote per independent sample."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Task
from ..data.quality import checked_ids
from ..errors import DataError


def _lookup(x: pd.DataFrame, y: pd.Series, columns: list[str], task: Task) -> pd.DataFrame:
    def centre(values: pd.Series) -> float | str:
        return float(values.mean()) if task == "regression" else str(values.mode().iloc[0])

    levels = ["+".join(columns[:i]) for i in range(1, len(columns) + 1)]
    result = pd.DataFrame(
        {"predicted": centre(y), "matched": "all", "n_train": len(y)}, index=x.index
    )
    for n, label in enumerate(levels, 1):
        keys = x[columns[:n]]
        complete = keys.notna().all(axis=1)
        tuples = pd.Series(list(keys.itertuples(index=False, name=None)), index=x.index)
        groups = y.groupby(tuples.reindex(y.index).where(complete), sort=False)
        values = tuples.map(groups.agg(centre))
        use = complete & values.notna()
        result.loc[use, "predicted"] = values[use]
        result.loc[use, "matched"] = label
        result.loc[use, "n_train"] = tuples[use].map(groups.size()).astype(int)
    result["control"] = levels[-1] + "_only" if levels else "training_mean"
    return result


def metadata_controls(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    target: str,
    batch: str | None = None,
    sex: str | None = None,
    task: Task = "regression",
) -> pd.DataFrame:
    """Predict from training sample means or majority labels, with no expression data.

    Index each frame by unique sample IDs. Test targets are ignored. A missing
    or unseen category falls back to the whole training set. The joint control
    tries batch alone first. The matched column records which rule was used.
    """
    columns = {name: col for name, col in (("batch", batch), ("sex", sex)) if col is not None}
    if (
        task not in ("regression", "classification")
        or target not in train
        or len({target, *columns.values()}) != 1 + len(columns)
        or not all(
            df.columns.is_unique and set(columns.values()) <= set(df) and len(df)
            for df in (train, test)
        )
    ):
        raise DataError("Use distinct available metadata columns and a training target")
    ids = checked_ids(pd.Series([*train.index, *test.index], dtype=object))
    if not ids.is_unique:
        raise DataError("Use one row per independent sample and disjoint train and test IDs")
    x = pd.DataFrame(index=pd.Index(ids, name="sample"))
    for role, col in columns.items():
        raw = pd.Series([*train[col], *test[col]], index=x.index, dtype=object).replace("", None)
        x[role] = checked_ids(raw.dropna(), role).reindex(x.index)
    y = train[target].set_axis(x.index[: len(train)])
    if task == "regression":
        y = pd.to_numeric(y, errors="coerce")
        if y.isna().any() or not np.isfinite(y).all():
            raise DataError("Require finite training ages")
    else:
        y = checked_ids(y, "class labels")
    specs: list[list[str]] = [[]] if task == "regression" else []
    specs.extend([col] for col in columns)
    if len(columns) == 2:
        specs.append(list(columns))
    if not specs:
        raise DataError("Provide batch or sex for a classification control")
    held = [_lookup(x, y, spec, task).iloc[len(train) :] for spec in specs]
    return pd.concat(held).reset_index()
