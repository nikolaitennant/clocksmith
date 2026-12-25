"""One interface over the neural networks and the classical estimators."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

from ..config import Config
from ..utils.types import Matrix

if TYPE_CHECKING:
    from .history import History


class Model(Protocol):
    """A trainable predictor of age from expression."""

    def fit(
        self, x_train: Matrix, y_train: np.ndarray, x_val: Matrix, y_val: np.ndarray
    ) -> History | None:
        """Train on the training cells, using validation cells for early stopping.

        Returns the per-epoch history for iteratively trained models.
        """

    def predict(self, x: Matrix) -> np.ndarray:
        """Class probabilities ``(n_cells, n_classes)``, or values ``(n_cells,)``."""

    def save(self, directory: Path) -> None:
        """Write the fitted model into ``directory``."""


def build_model(config: Config, n_genes: int, n_classes: int | None) -> Model:
    """Create the untrained model named by ``config.model.name``.

    Parameters
    ----------
    config
        The run configuration.
    n_genes
        Number of input genes.
    n_classes
        Number of classes, or ``None`` for regression.
    """
    if config.model.is_neural:
        from .neural import NeuralModel

        return NeuralModel.from_config(config, n_genes, n_classes)
    from .classical import ClassicalModel

    return ClassicalModel.from_config(config)


def load_model(directory: Path, config: Config) -> Model:
    """Load a model saved by :meth:`Model.save`.

    ``config`` is the configuration stored with the run, which describes the
    architecture the weights belong to.
    """
    if config.model.is_neural:
        from .neural import NeuralModel

        return NeuralModel.load(directory, config)
    from .classical import ClassicalModel

    return ClassicalModel.load(directory, config)
