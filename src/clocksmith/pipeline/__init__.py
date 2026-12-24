"""Training and evaluating a model, and the run folder that records it.

Every run writes a self-contained folder in its dataset's results folder
(see :mod:`clocksmith.results`)::

    config.yaml          the full configuration the run used
    run.json             what it predicted, when, with which versions, validation scores
    preprocessor.json    genes, class order and scaling fitted on training cells
    model.*              the fitted model
    history.json         per-epoch curves (neural models)
    metrics.json         scores on the held-out cells, with baselines
    metrics_by_group.csv scores per sex, cell type, ... (evaluation.group_by)
    predictions.csv      one row per held-out cell
    plots/

Evaluation reads everything it needs from that folder, so a model is always
scored with the preprocessing and settings it was trained with.
"""

from .runs import SHORTCUTS, find_run, load_cells, load_run, load_run_config
from .scoring import CELL_FILTERS, evaluate, evaluation_dir, predict, prediction_table
from .training import TrainResult, train

__all__ = [
    "CELL_FILTERS",
    "SHORTCUTS",
    "TrainResult",
    "evaluate",
    "evaluation_dir",
    "find_run",
    "load_cells",
    "load_run",
    "load_run_config",
    "predict",
    "prediction_table",
    "train",
]
