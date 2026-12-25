"""Scoring predictions against known labels."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import Task
from .utils.types import Matrix


def classification_metrics(
    y_true: np.ndarray, probabilities: np.ndarray, classes: tuple[str, ...]
) -> dict[str, Any]:
    """Score class probabilities.

    Parameters
    ----------
    y_true
        True class indices into ``classes``.
    probabilities
        Array of shape ``(n_cells, n_classes)`` with columns in ``classes`` order.
    classes
        Class labels in output order.

    Returns
    -------
    dict
        ``accuracy``; ``f1``, ``precision`` and ``recall``, macro-averaged over
        the classes that occur among the true or predicted labels; ``auc``,
        the one-vs-rest area under the ROC curve averaged over the classes
        that have cells here (``None`` if only one does); ``confusion_matrix``
        with rows as true and columns as predicted class; and ``per_class``
        scores.

    Notes
    -----
    Averaging over the classes that occur, not over all the model's classes,
    matters when cells of some class are absent, as when a model trained on
    every age is scored on a subset. A class with no cells and no predictions
    would otherwise count as a score of zero.
    """
    labels = np.arange(len(classes))
    y_pred = probabilities.argmax(axis=1)
    precision, recall, f1, support = skm.precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    occurs = (support > 0) | (np.bincount(y_pred, minlength=len(classes)) > 0)
    return {
        "accuracy": float(skm.accuracy_score(y_true, y_pred)),
        "f1": float(f1[occurs].mean()),
        "precision": float(precision[occurs].mean()),
        "recall": float(recall[occurs].mean()),
        "auc": _auc(y_true, probabilities),
        "confusion_matrix": skm.confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(classes)
        },
    }


def _auc(y_true: np.ndarray, probabilities: np.ndarray) -> float | None:
    """Mean one-vs-rest AUC over the classes that have cells."""
    present = np.unique(y_true)
    if len(present) < 2:
        return None
    areas = [skm.roc_auc_score(y_true == index, probabilities[:, index]) for index in present]
    return float(np.mean(areas))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    """Mean squared, root-mean-squared and mean absolute error, R² and Pearson r.

    Pearson r is ``None`` when the truth or the predictions are constant.
    """
    mse = float(skm.mean_squared_error(y_true, y_pred))
    constant = np.ptp(y_true) == 0 or np.ptp(y_pred) == 0
    return {
        "mse": mse,
        "rmse": mse**0.5,
        "mae": float(skm.mean_absolute_error(y_true, y_pred)),
        "r2": float(skm.r2_score(y_true, y_pred)),
        "pearson_r": None if constant else float(np.corrcoef(y_true, y_pred)[0, 1]),
    }


def score(
    y_true: np.ndarray,
    predictions: np.ndarray,
    task: Task,
    classes: tuple[str, ...] | None,
) -> dict[str, Any]:
    """Dispatch to the metrics for ``task``."""
    if task == "regression":
        return regression_metrics(y_true, predictions)
    return classification_metrics(y_true, predictions, _required(classes))


def _required(classes: tuple[str, ...] | None) -> tuple[str, ...]:
    if classes is None:
        raise ValueError("Classification needs the class labels")
    return classes


def summarise_targets(y_train: np.ndarray, task: Task, n_classes: int | None) -> dict[str, Any]:
    """Summarise the training targets for the trivial baselines."""
    if task == "regression":
        return {"mean": float(np.mean(y_train)), "median": float(np.median(y_train))}
    if n_classes is None:
        raise ValueError("Classification needs the number of classes")
    return {"class_counts": np.bincount(y_train, minlength=n_classes).tolist()}


def baseline_metrics(
    train_targets: dict[str, Any],
    y_true: np.ndarray,
    task: Task,
    classes: tuple[str, ...] | None,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Scores of predictors that ignore expression entirely.

    The baselines are built from the *training* targets (as summarised by
    :func:`summarise_targets`) and scored on ``y_true``, exactly as the model
    is, so the comparison is fair.

    Returns
    -------
    dict
        For classification, ``majority_class`` (always the commonest training
        class) and ``class_prior`` (classes drawn at random with training
        frequencies). For regression, ``mean`` and ``median`` of the training
        targets.
    """
    if task == "regression":
        return {
            name: regression_metrics(
                y_true, np.full(len(y_true), train_targets[name], dtype=np.float32)
            )
            for name in ("mean", "median")
        }

    classes = _required(classes)
    counts = np.asarray(train_targets["class_counts"], dtype=float)
    prior = counts / counts.sum()
    majority = np.zeros((len(y_true), len(classes)))
    majority[:, prior.argmax()] = 1.0
    rng = np.random.default_rng(seed)
    drawn = np.eye(len(classes))[rng.choice(len(classes), size=len(y_true), p=prior)]
    return {
        "majority_class": classification_metrics(y_true, majority, classes),
        "class_prior": classification_metrics(y_true, drawn, classes),
    }


def depth_features(counts: Matrix) -> np.ndarray:
    """Per-cell sequencing depth: log total counts and log genes detected."""
    total = np.asarray(counts.sum(axis=1)).ravel()
    detected = np.asarray((counts > 0).sum(axis=1)).ravel()
    return np.log1p(np.column_stack([total, detected]).astype(np.float64))


def fit_depth_baseline(counts: Matrix, y: np.ndarray, task: Task) -> Pipeline:
    """Fit a model that predicts the target from sequencing depth alone.

    Depth is a technical property of a library, not of the biology being
    studied. If this baseline scores well, batches or libraries that differ
    in depth are giving the target away, and a model given every gene has
    that shortcut available too.
    """
    estimator = (
        LogisticRegression(max_iter=1000) if task == "classification" else LinearRegression()
    )
    baseline: Pipeline = make_pipeline(StandardScaler(), estimator)
    return baseline.fit(depth_features(counts), y)


def score_depth_baseline(
    baseline: Pipeline,
    counts: Matrix,
    y_true: np.ndarray,
    task: Task,
    classes: tuple[str, ...] | None,
) -> dict[str, Any]:
    """Score a fitted depth baseline on new cells."""
    features = depth_features(counts)
    if task == "regression":
        return regression_metrics(y_true, baseline.predict(features))
    return classification_metrics(y_true, baseline.predict_proba(features), _required(classes))


def expected_value(probabilities: np.ndarray, classes: tuple[str, ...]) -> np.ndarray | None:
    """Probability-weighted mean of the class values, when classes are numbers.

    For an age classifier this is a continuous predicted age. Its difference
    from a cell's true age is the cell's age acceleration: positive when the
    cell looks older than it is.

    Returns ``None`` when the class labels are not all numeric.
    """
    try:
        values = np.asarray([float(label) for label in classes])
    except ValueError:
        return None
    expected: np.ndarray = probabilities @ values
    return expected


def scores_by_group(
    groups: pd.DataFrame,
    y_true: np.ndarray,
    predictions: np.ndarray,
    task: Task,
    classes: tuple[str, ...] | None,
) -> pd.DataFrame:
    """Score the cells of each group separately.

    Parameters
    ----------
    groups
        One column per grouping, one row per scored cell, in the same order
        as ``y_true`` and ``predictions``.
    y_true, predictions, task, classes
        As for :func:`score`.

    Returns
    -------
    pandas.DataFrame
        One row per value of each column, giving the number of cells and the
        scalar scores for those cells alone.
    """
    rows = []
    for column in groups.columns:
        values = groups[column].astype(str).to_numpy()
        for value in sorted(set(values)):
            members = values == value
            scores = score(y_true[members], predictions[members], task, classes)
            scalars = {k: v for k, v in scores.items() if isinstance(v, int | float) or v is None}
            rows.append(
                {"column": column, "group": value, "n_cells": int(members.sum()), **scalars}
            )
    return pd.DataFrame(rows)
