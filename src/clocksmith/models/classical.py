"""Linear models, random forests and gradient-boosted trees."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Self

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.utils._param_validation import InvalidParameterError

from ..config import Config, Task
from ..errors import ClocksmithError, ConfigError
from ..utils.openmp import refuse_openmp_clash
from ..utils.types import Matrix
from .extensions import construct, logistic_regression, regularized
from .files import SKLEARN_FILE, XGBOOST_FILE
from .history import History
from .numeric import ARRAY_FILE, NumericEstimator


def _build_estimator(config: Config) -> Any:
    name, task = config.model.name, config.model.task
    try:
        if name == "custom":
            return construct(config)
        if name in ("ridge", "lasso", "elastic_net", "ordinal"):
            return regularized(config)
        # Older study files use "logistic" for both tasks.
        if name == "linear" or (name == "logistic" and task == "regression"):
            return LinearRegression()
        if name == "logistic":
            return logistic_regression(**config.logistic, random_state=config.seed)
        if name == "random_forest":
            forest = RandomForestClassifier if task == "classification" else RandomForestRegressor
            return forest(**config.random_forest, random_state=config.seed)

        refuse_openmp_clash(loading="xgboost", loaded="torch")
        try:
            import xgboost
        except ImportError as error:
            raise ClocksmithError(
                "The xgboost model needs the xgboost package: pip install 'clocksmith[xgboost]'"
            ) from error
        booster = xgboost.XGBClassifier if task == "classification" else xgboost.XGBRegressor
        return booster(**config.xgboost, random_state=config.seed)
    except TypeError as error:
        raise ConfigError(f"{name}: {error}") from error


def _boosting_history(results: dict[str, dict[str, list[float]]]) -> History:
    """Training and validation loss per boosting round, as a :class:`History`."""
    train, validation = results["validation_0"], results["validation_1"]
    metric = next(iter(train))
    losses = [float(v) for v in train[metric]]
    return History(
        metrics={"loss": losses, "val_loss": [float(v) for v in validation[metric]]},
        best_epoch=len(losses),
    )


class ClassicalModel:
    """A scikit-learn or XGBoost estimator behind the common model interface."""

    def __init__(self, estimator: Any, config: Config) -> None:
        self.estimator = estimator
        self.name = config.model.name
        self.task: Task = config.model.task

    @classmethod
    def from_config(cls, config: Config) -> Self:
        return cls(_build_estimator(config), config)

    def fit(
        self, x_train: Matrix, y_train: np.ndarray, x_val: Matrix, y_val: np.ndarray
    ) -> History | None:
        """Fit the estimator; XGBoost also records its loss per boosting round.

        The validation cells are only watched, never used to stop early.
        """
        try:
            if self.name == "xgboost":
                watched = [(x_train, y_train), (x_val, y_val)]
                self.estimator.fit(x_train, y_train, eval_set=watched, verbose=False)
                return _boosting_history(self.estimator.evals_result())
            if self.name in {"elastic_net", "lasso"}:
                # Avoid float32 stalls on wide, small-sample count matrices.
                x_train = x_train.astype(np.float64)
            self.estimator.fit(x_train, y_train)
            if self.task == "classification" and self.name == "custom":
                classes = getattr(self.estimator, "classes_", None)
                if (
                    classes is None
                    or not hasattr(self.estimator, "predict_proba")
                    or not np.array_equal(classes, np.unique(y_train))
                ):
                    raise ConfigError(
                        "A classifier needs predict_proba with classes_ in encoded order"
                    )
        except InvalidParameterError as error:
            raise ConfigError(f"{self.name}: {error}") from error
        return None

    def predict(self, x: Matrix) -> np.ndarray:
        if self.task == "regression":
            output = np.asarray(self.estimator.predict(x), dtype=np.float32)
            if output.shape != (x.shape[0],) or not np.isfinite(output).all():
                raise ConfigError("Regression models must emit one finite number per row")
            return output
        # Columns follow the class indices the estimator was trained on, which
        # are the preprocessor's classes in order.
        prob = np.asarray(self.estimator.predict_proba(x), dtype=np.float32)
        if self.name == "custom" and (
            prob.shape != (x.shape[0], len(self.estimator.classes_))
            or (prob < 0).any()
            or not np.allclose(prob.sum(axis=1), 1)
        ):
            raise ConfigError("A classifier must emit a probability distribution per row")
        return prob

    def save(self, directory: Path) -> None:
        if self.name == "xgboost":
            self.estimator.save_model(directory / XGBOOST_FILE)
        else:
            joblib.dump(self.estimator, directory / SKLEARN_FILE)

    @classmethod
    def load(cls, directory: Path, config: Config) -> Self:
        """Load a saved estimator.

        scikit-learn models are stored with joblib, which can run code when
        loaded: only open run directories you trust.
        """
        if config.model.name == "xgboost":
            estimator = _build_estimator(config)
            estimator.load_model(directory / XGBOOST_FILE)
        elif (directory / ARRAY_FILE).is_file():
            estimator = NumericEstimator(directory / ARRAY_FILE, config.model.name)
        else:
            estimator = joblib.load(directory / SKLEARN_FILE)
        return cls(estimator, config)
