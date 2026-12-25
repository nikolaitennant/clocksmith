"""Prediction-only arrays for sharing built-in scikit-learn clocks without pickle."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, cast

import numpy as np
from scipy.special import expit, softmax

from ..errors import ClocksmithError
from ..utils.types import Matrix

ARRAY_FILE = "estimator.npz"


def _check_logistic_link(model: Any) -> None:
    """Reject fitted probability rules that the array format cannot represent."""
    binary = len(model.classes_) == 2
    mode = getattr(model, "multi_class", None)
    if binary and mode == "multinomial":
        # Historical sklearn applied softmax to [-margin, margin].
        link = "binary multinomial"
    elif not binary and (mode == "ovr" or model.solver == "liblinear" or len(model.n_iter_) > 1):
        # Separate fits record one iteration count per class, except liblinear
        # which records the maximum. This also catches older newton-cholesky defaults.
        link = "multiclass one-vs-rest"
    else:
        return
    raise ClocksmithError(
        f"Numerical export would change probabilities for a {link} classifier. "
        "Keep the original run or refit with the default logistic settings."
    )


def numeric_state(model: Any, name: str) -> bytes:
    """Translate an explicitly trusted fitted estimator into arrays of numbers."""
    data: dict[str, np.ndarray] = {}
    if name == "random_forest":
        trees = [t.tree_ for t in model.estimators_]
        offsets = np.cumsum([0, *(t.node_count for t in trees[:-1])])
        data["roots"] = offsets
        data["feature"] = np.concatenate([t.feature for t in trees])
        data["threshold"] = np.concatenate([t.threshold for t in trees])
        for side in ("left", "right"):
            data[side] = np.concatenate(
                [
                    getattr(t, "children_" + side) + start
                    for t, start in zip(trees, offsets, strict=True)
                ]
            )
        data["values"] = np.concatenate([t.value[:, 0, :] for t in trees])
    elif name == "ordinal":
        for threshold in model.models:
            _check_logistic_link(threshold)
        data["coef"] = np.vstack([t.coef_ for t in model.models])
        data["bias"] = np.concatenate([t.intercept_ for t in model.models])
    elif name in {"ridge", "lasso", "elastic_net", "linear", "logistic"}:
        if hasattr(model, "classes_"):
            _check_logistic_link(model)
        data["coef"] = np.asarray(model.coef_)
        data["bias"] = np.asarray(model.intercept_)
    else:
        raise ClocksmithError(
            "Only built-in linear, ordinal and forest estimators support numerical export"
        )
    buf = io.BytesIO()
    np.savez(buf, **cast(dict[str, Any], data))
    return buf.getvalue()


class NumericEstimator:
    """Apply a stored linear predictor, cumulative logits or a forest."""

    def __init__(self, path: Path, name: str):
        self.name = name
        with np.load(path, allow_pickle=False) as data:
            self.arrays = {k: data[k] for k in data.files}
        if not all(a.dtype.kind in "fiu" and np.isfinite(a).all() for a in self.arrays.values()):
            raise ClocksmithError("Invalid numeric estimator arrays")

    def _trees(self, x: Matrix, classifier: bool) -> np.ndarray:
        a = self.arrays
        output = np.zeros((x.shape[0], a["values"].shape[1]), dtype=float)
        # sklearn quantizes inputs to float32 before comparing with double thresholds.
        x = x.astype(np.float32, copy=False)
        for root in a["roots"]:
            nodes = np.full(x.shape[0], root, dtype=np.int64)
            while True:
                columns = a["feature"][nodes]
                rows = np.flatnonzero(columns >= 0)
                if not len(rows):
                    break
                current = nodes[rows]
                observed = np.asarray(x[rows, columns[rows]]).ravel()
                new = np.where(
                    observed <= a["threshold"][current], a["left"][current], a["right"][current]
                )
                if (new <= current).any() or (new >= len(a["feature"])).any():
                    raise ClocksmithError("Invalid decision tree edges")
                nodes[rows] = new
            values = a["values"][nodes]
            output += values / values.sum(axis=1, keepdims=True) if classifier else values
        return output / len(a["roots"])

    def _linear(self, x: Matrix) -> np.ndarray:
        return np.asarray(x @ self.arrays["coef"].T + self.arrays["bias"])

    def predict(self, x: Matrix) -> np.ndarray:
        """Predict numeric age."""
        if self.name == "random_forest":
            return self._trees(x, False).ravel()
        return self._linear(x).ravel()

    def predict_proba(self, x: Matrix) -> np.ndarray:
        """Predict probabilities in the stored class order."""
        if self.name == "random_forest":
            return self._trees(x, True)
        logits = self._linear(x)
        if self.name == "ordinal":
            return -np.diff(
                np.minimum.accumulate(expit(logits), axis=1), axis=1, prepend=1.0, append=0.0
            )
        if logits.shape[1] == 1:
            p = expit(logits[:, 0])
            return np.column_stack([1 - p, p])
        return np.asarray(softmax(logits, axis=1))
