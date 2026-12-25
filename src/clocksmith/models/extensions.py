"""Trusted in-process model factories and interpretable regularized estimators."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from typing import Any, Literal, get_args

import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, LogisticRegression, Ridge

from ..config import Config, ModelName
from ..errors import ConfigError
from ..utils.types import Matrix

_FACTORIES: dict[str, tuple[str, Callable[..., Any]]] = {}
SIZES = {"small": (16,), "medium": (32, 64), "large": (32, 64, 128), "timeflies": (32, 64, 128)}


def register_model(
    name: str, factory: Callable[..., Any], *, kind: Literal["sklearn", "torch"] = "sklearn"
) -> None:
    """Register trusted Python code explicitly for this process.

    sklearn factories receive seed and model.options as keywords. Torch factories
    also receive n_genes and n_outputs and return an nn.Module that emits logits.
    Use a versioned name. Register the same torch factory before reloading.
    No import paths are executed from YAML.
    """
    if not name.strip() or kind not in {"torch", "sklearn"} or not callable(factory):
        raise ConfigError("Give a nonempty adapter name, callable factory and supported kind")
    if name in _FACTORIES and _FACTORIES[name] != (kind, factory):
        raise ConfigError(f"Adapter {name} already exists. Choose a versioned name.")
    _FACTORIES[name] = (kind, factory)


def adapter(name: str) -> dict[str, str]:
    """Return model settings for a previously registered factory."""
    if name not in _FACTORIES:
        raise ConfigError(f"Register adapter {name!r} in this Python process first")
    kind = _FACTORIES[name][0]
    return {"model.name": "custom_torch" if kind == "torch" else "custom", "model.adapter": name}


def study_model(name: str) -> dict[str, str]:
    """Resolve a study name without silently replacing a registered adapter."""
    if name not in get_args(ModelName):
        return adapter(name)
    if name in _FACTORIES:
        raise ConfigError(
            f"Both a built-in model and a registered adapter use {name!r}. "
            "Give the adapter a versioned name in a fresh Python session."
        )
    return {"model.name": name}


def construct(config: Config, **shape: int) -> Any:
    """Build a new, unfitted instance for each split."""
    name = config.model.adapter or ""
    if adapter(name)["model.name"] != config.model.name:
        raise ConfigError("Registered model kind differs from the saved config")
    return _FACTORIES[name][1](seed=config.seed, **shape, **config.model.options)


def cnn_settings(
    complexity: str = "medium",
    *,
    filters: Sequence[int] | None = None,
    dense: Sequence[int] | None = None,
    dropout: float = 0.5,
    activation: str = "relu",
    kernel: int = 3,
) -> dict[str, Any]:
    """Return compatible CNN block settings for train(settings=...) or a study variant.

    The timeflies preset sets the architecture only here. Use preset="timeflies"
    in train for the original split and training hyperparameters too.
    """
    if complexity not in SIZES:
        raise ConfigError(f"Unknown CNN complexity. Choose from {list(SIZES)}")
    blocks = list(SIZES[complexity] if filters is None else filters)
    units = list(([128] if len(blocks) == 1 else [128, 64]) if dense is None else dense)
    if not blocks or any(x <= 0 for x in blocks + units + [kernel]):
        raise ConfigError("Choose positive CNN filter widths, hidden units and kernel size")
    n = len(blocks)
    values = {
        "cnn.filters": blocks,
        "cnn.dense_units": units,
        "cnn.kernel_sizes": [kernel] * n,
        "cnn.strides": [1] * n,
        "cnn.paddings": ["same"] * n,
        "cnn.pool_sizes": [2] * n,
        "cnn.pool_strides": [2] * n,
        "cnn.dropout": dropout,
        "cnn.activation": activation,
    }
    Config().with_overrides(values)
    return values


def logistic_regression(**options: Any) -> LogisticRegression:
    """Keep the inverse penalty in existing configurations across sklearn versions."""
    if "C" in options and "alpha" in inspect.signature(LogisticRegression).parameters:
        strength = options.pop("C")
        if "alpha" in options:
            raise ConfigError("Set either C or alpha for logistic regression, not both")
        if not isinstance(strength, int | float) or not strength > 0:
            raise ConfigError("Expected a positive C for logistic regression")
        options["alpha"] = 1.0 / strength
    return LogisticRegression(**options)


class OrdinalClassifier:
    """Fit cumulative logistic thresholds and project tails to a decreasing sequence."""

    def __init__(self, **options: Any) -> None:
        self.options = options

    def fit(self, x: Matrix, y: np.ndarray) -> None:
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2 or not np.array_equal(
            self.classes_, np.arange(len(self.classes_))
        ):
            raise ConfigError("Ordinal training needs two or more consecutive encoded classes")
        self.models = []
        for threshold in self.classes_[:-1]:
            self.models.append(logistic_regression(**self.options).fit(x, y > threshold))

    def predict_proba(self, x: Matrix) -> np.ndarray:
        tails = np.column_stack([model.predict_proba(x)[:, 1] for model in self.models])
        tails = np.minimum.accumulate(tails, axis=1)
        return -np.diff(tails, axis=1, prepend=1.0, append=0.0)


def regularized(config: Config) -> Any:
    """Use L1, L2 or elastic-net penalties for numeric and categorical targets."""
    name = config.model.name
    options = config.model.options.copy()
    options.setdefault("random_state", config.seed)
    options.setdefault("max_iter", 30000 if name in {"elastic_net", "lasso"} else 3000)
    if name == "ordinal":
        return OrdinalClassifier(**options)
    if config.model.task == "regression":
        return {"ridge": Ridge, "lasso": Lasso, "elastic_net": ElasticNet}[name](**options)
    ratio = {"ridge": 0.0, "lasso": 1.0, "elastic_net": options.pop("l1_ratio", 0.5)}[name]
    options.setdefault("solver", "lbfgs" if name == "ridge" else "saga")
    # sklearn 1.8 deprecated penalty in favour of l1_ratio for every solver.
    if inspect.signature(LogisticRegression).parameters["l1_ratio"].default is None:
        options["penalty"] = {"ridge": "l2", "lasso": "l1", "elastic_net": "elasticnet"}[name]
        if name == "elastic_net":
            options["l1_ratio"] = ratio
    else:
        options["l1_ratio"] = ratio
    return logistic_regression(**options)
