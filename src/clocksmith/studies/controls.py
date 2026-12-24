"""Negative controls using one feature row per independent sample."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..errors import DataError
from .folds import Fold
from .inputs import cell_fractions
from .metadata import metadata_controls
from .plan import Plan


def _features(p: Plan) -> tuple[pd.Series, dict[str, pd.DataFrame]]:
    s = p.study
    key = s.cells.obs[s.sample].astype(str)
    labels = s.cells.obs[s.age].astype(str).groupby(key).first()
    depth = s.audit.loc[key.index, "total_counts"].groupby(key).median()
    views = {"depth": np.log1p(depth).to_frame()}
    for name, column in (("batch", s.batch), ("composition", s.cell_type)):
        if column:
            views[name] = cell_fractions(
                s.cells.obs, key.name, column, "n_cells" if s.aggregation else None
            )
    return labels, views


def _predict_control(
    p: Plan, fold: Fold, labels: pd.Series, features: pd.DataFrame | None
) -> np.ndarray:
    y = labels.loc[list(fold.train)]
    regression = p.task == "regression"
    if regression:
        y = pd.to_numeric(y)
    if features is None:
        return np.repeat(y.median() if regression else y.mode().iloc[0], len(fold.test))
    train = features.loc[list(fold.train)]
    used = train.columns[train.ne(0).any()]
    if not len(used):
        return _predict_control(p, fold, labels, None)
    # A fixed penalty on a low-variance feature can make an informative
    # control look constant. Learn its scale only from this fold's training set.
    estimator = Ridge() if regression else LogisticRegression(max_iter=2000, random_state=42)
    model = make_pipeline(StandardScaler(), estimator)
    model.fit(train[used], y)
    return np.asarray(model.predict(features.loc[list(fold.test), used]))


def _metadata(p: Plan, labels: pd.Series) -> pd.DataFrame:
    s = p.study
    key = s.cells.obs[s.sample].astype(str)
    data = labels.to_frame("target")
    for role, col in (("batch", s.batch), ("sex", s.sex)):
        if col:
            groups = s.cells.obs[col].groupby(key)
            # A donor spanning batches has no single batch to look up.
            data[role] = groups.first().where(groups.nunique(dropna=False).eq(1))
    parts = []
    for fold in p.folds:
        part = metadata_controls(
            data.loc[list(fold.train)],
            data.loc[list(fold.test)],
            target="target",
            batch="batch" if s.batch else None,
            sex="sex" if s.sex else None,
            task=p.task,
        )
        part["fold"] = fold.number
        part["observed"] = part["sample"].map(labels)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def controls(p: Plan) -> pd.DataFrame:
    """Use training-only nuisance predictors, never available for model selection."""
    labels, views = _features(p)
    baseline = "median" if p.task == "regression" else "majority"
    result = []
    for name, x in [(baseline, None), *views.items()]:
        for fold in p.folds:
            values = _predict_control(p, fold, labels, x)
            for key, y in zip(fold.test, values, strict=True):
                result.append(
                    {
                        "control": name,
                        "sample": key,
                        "fold": fold.number,
                        "observed": labels.loc[key],
                        "predicted": y,
                    }
                )
    frame = pd.DataFrame(result)
    if p.study.batch or p.study.sex or p.task == "regression":
        frame = pd.concat([frame, _metadata(p, labels)], ignore_index=True)
    if p.task == "regression":
        frame["unit_mae"] = (frame.predicted - pd.to_numeric(frame.observed)).abs()
    else:
        frame["unit_accuracy"] = frame.predicted.eq(frame.observed).astype(float)
    return frame


def permutation_check(units: pd.DataFrame, repeats: int, *, seed: int = 42) -> pd.DataFrame:
    """Shuffle true ages across sample means. This is a diagnostic with predictions fixed."""
    if "estimate" not in units:
        raise DataError("Fixed-score age permutation requires continuous estimates")
    rng = np.random.default_rng(seed)
    y = pd.to_numeric(units.observed).to_numpy()
    predictions = units.estimate.to_numpy()
    return pd.DataFrame(
        {
            "iteration": range(repeats + 1),
            "unit_mae": [
                float(np.abs(predictions - (rng.permutation(y) if i else y)).mean())
                for i in range(repeats + 1)
            ],
        }
    )
