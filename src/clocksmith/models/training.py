"""Training loop for the neural networks."""

from __future__ import annotations

import copy
import itertools
import logging
import math
from collections.abc import Iterator

import numpy as np
import torch
from scipy import sparse
from torch import nn

from ..config import Task, TrainingConfig
from ..errors import ClocksmithError
from ..utils.device import resolve_device
from ..utils.types import Matrix
from .history import History

logger = logging.getLogger(__name__)

# Keras' Adam epsilon (PyTorch's default is 1e-8), so that the timeflies
# preset trains like the published model, which was built in Keras.
_ADAM_EPS = 1e-7


def _to_tensor(x: Matrix, device: torch.device) -> torch.Tensor:
    dense = x.toarray() if sparse.issparse(x) else np.asarray(x)
    return torch.as_tensor(dense, dtype=torch.float32, device=device)


def _batches(
    x: Matrix,
    y: np.ndarray,
    batch_size: int,
    device: torch.device,
    rng: np.random.Generator | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield ``(x, y)`` batches on ``device``, shuffled when ``rng`` is given.

    Sparse matrices are densified one batch at a time, so a dataset never has
    to fit in memory as a dense array.
    """
    n = x.shape[0]
    order = rng.permutation(n) if rng is not None else np.arange(n)
    edges = [*range(0, n, batch_size), n]
    if len(edges) > 2 and edges[-1] - edges[-2] == 1:
        # Batch normalisation cannot run on one cell, so a lone trailing cell
        # joins the batch before it.
        del edges[-2]
    for start, stop in itertools.pairwise(edges):
        # Sorting keeps sparse row lookups cheap; order within a batch is irrelevant.
        index = np.sort(order[start:stop])
        yield _to_tensor(x[index], device), torch.as_tensor(y[index], device=device)


def _targets(y: np.ndarray, task: Task) -> np.ndarray:
    if task == "classification":
        return np.asarray(y, dtype=np.int64)
    return np.asarray(y, dtype=np.float32).reshape(-1, 1)


def _run_epoch(
    model: nn.Module,
    batches: Iterator[tuple[torch.Tensor, torch.Tensor]],
    loss_fn: nn.Module,
    task: Task,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    """Run one pass and return the mean loss and the task's headline metric."""
    training = optimizer is not None
    model.train(training)
    total_loss = total_metric = 0.0
    n_seen = 0
    with torch.set_grad_enabled(training):
        for x, y in batches:
            output = model(x)
            loss = loss_fn(output, y)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            n_seen += len(y)
            total_loss += loss.item() * len(y)
            if task == "classification":
                total_metric += (output.argmax(dim=1) == y).sum().item()
            else:
                total_metric += (output - y).abs().sum().item()

    metric = "accuracy" if task == "classification" else "mae"
    return {"loss": total_loss / n_seen, metric: total_metric / n_seen}


def fit(
    model: nn.Module,
    x_train: Matrix,
    y_train: np.ndarray,
    x_val: Matrix,
    y_val: np.ndarray,
    *,
    task: Task,
    settings: TrainingConfig,
    seed: int,
    device: str | torch.device,
) -> History:
    """Train ``model`` in place with Adam and early stopping.

    Training stops once the validation loss has gone ``settings.patience`` epochs
    without improving, and the model is left holding the weights from its best
    epoch.

    Parameters
    ----------
    model
        Network returning logits (classification) or one value per cell
        (regression).
    x_train, x_val
        Expression matrices, dense or scipy-sparse, of shape
        ``(n_cells, n_genes)``.
    y_train, y_val
        Integer class indices for classification, floats for regression.
    task
        ``"classification"`` or ``"regression"``.
    settings
        Epochs, batch size, learning rate and patience.
    seed
        Seeds the order in which training cells are batched.
    device
        ``"auto"``, or anything :class:`torch.device` accepts.

    Returns
    -------
    History
        Per-epoch ``loss``/``val_loss`` and accuracy (or mean absolute error).
    """
    device = resolve_device(device)
    y_train, y_val = _targets(y_train, task), _targets(y_val, task)

    model.to(device)
    loss_fn = nn.CrossEntropyLoss() if task == "classification" else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate, eps=_ADAM_EPS)
    rng = np.random.default_rng(seed)

    history = History()
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, settings.epochs + 1):
        train = _run_epoch(
            model,
            _batches(x_train, y_train, settings.batch_size, device, rng),
            loss_fn,
            task,
            optimizer,
        )
        val = _run_epoch(model, _batches(x_val, y_val, settings.batch_size, device), loss_fn, task)
        if not (math.isfinite(train["loss"]) and math.isfinite(val["loss"])):
            raise ClocksmithError(
                f"Training diverged at epoch {epoch}: the loss is not a finite number. "
                "Check the inputs and targets for missing or infinite values, or lower "
                "training.learning_rate."
            )
        history.log(**train, **{f"val_{name}": value for name, value in val.items()})
        logger.info(
            "epoch %d/%d  loss %.4f  val_loss %.4f",
            epoch,
            settings.epochs,
            train["loss"],
            val["loss"],
        )

        if val["loss"] < best_loss:
            best_loss = val["loss"]
            best_state = copy.deepcopy(model.state_dict())
            history.best_epoch = epoch
        elif epoch - history.best_epoch >= settings.patience:
            logger.info("Stopping: no lower validation loss for %d epochs", settings.patience)
            break

    model.load_state_dict(best_state)
    logger.info(
        "Kept the weights from epoch %d of %d (val_loss %.4f)",
        history.best_epoch,
        history.epochs_run,
        history.best_val_loss,
    )
    return history


@torch.no_grad()
def predict(
    model: nn.Module,
    x: Matrix,
    *,
    task: Task,
    device: str | torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    """Return class probabilities (classification) or predicted values (regression)."""
    device = resolve_device(device)
    model.to(device).eval()
    outputs = []
    for start in range(0, x.shape[0], batch_size):
        output = model(_to_tensor(x[start : start + batch_size], device))
        if task == "classification":
            output = torch.softmax(output, dim=1)
        outputs.append(output.cpu().numpy())
    result = np.concatenate(outputs)
    return result if task == "classification" else result.ravel()
