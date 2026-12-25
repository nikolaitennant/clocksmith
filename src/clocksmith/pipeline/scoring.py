"""Evaluate a saved model on held-out cells or predict on a new dataset."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import anndata as ad
import joblib
import numpy as np
import pandas as pd

from .. import evaluation, results
from ..batch_correction.frozen import transform_counts
from ..config import Config
from ..data import io
from ..data.holdout import split_evidence
from ..data.prepare import (
    MissingGenes,
    Preprocessor,
    filter_cells,
)
from ..data.quality import expression_signature, require_ids
from ..errors import ConfigError, DataError
from ..files import (
    DEPTH_BASELINE_FILE,
    GROUP_METRICS_FILE,
    METRICS_FILE,
    PREDICTIONS_FILE,
    RUN_FILE,
)
from ..models.base import Model
from . import plots
from .runs import _read_json, _write_json, load_cells, load_run, load_run_config

logger = logging.getLogger(__name__)


CELL_FILTERS = {
    "sex": "data.sex",
    "cell_type": "data.cell_type",
    "where": "data.where",
    "include_mixed_sex": "data.include_mixed_sex",
}


def evaluate(
    run_dir: str | Path,
    adata: ad.AnnData | None = None,
    device: str = "auto",
    *,
    data: str | Path | ad.AnnData | None = None,
    layer: str | None = None,
    **cells: Any,
) -> dict[str, Any]:
    """Score a trained run on held-out cells, or on cells it was not trained for.

    Examples
    --------
    >>> clocksmith.evaluate(run)  # doctest: +SKIP
    >>> clocksmith.evaluate(run, sex="male")  # a female clock on held-out males
    >>> clocksmith.evaluate(run, data="other_lab.h5ad")  # every cell of another dataset

    Parameters
    ----------
    run_dir
        The trained run.
    adata
        The run's own cells, needed only for a run trained on cells passed
        from memory.
    device
        Where to run the model.
    data
        A file or cells in memory to score without the original split.
        Check sample independence separately before claiming external validation.
    layer
        Expression source for external data. Defaults to the training layer.
    **cells
        Cell filters to score with instead of the run's own: ``sex``,
        ``cell_type``, ``where`` and ``include_mixed_sex``.

    Returns
    -------
    dict
        The scores, with baseline scores under ``"baselines"`` when enabled.
        The run's own evaluation is written into the run folder; any other is
        written to ``evaluations/<cells>/`` inside it, so the original stays.
    """
    run_dir = Path(run_dir)
    unknown = sorted(set(cells) - set(CELL_FILTERS))
    if unknown:
        raise ConfigError(
            f"Unknown cell filter {unknown[0]!r}; use one of {', '.join(CELL_FILTERS)}"
        )
    config, preprocessor, model = load_run(run_dir, device)
    scored = config.with_overrides({CELL_FILTERS[k]: v for k, v in cells.items()})

    split: dict[str, Any] = {"test_unit": "external", "weighting": "cell", "groups": {}}
    if data is None:
        if layer is not None:
            raise ConfigError(
                "Specify layer only with external data. Held-out cells use the training layer."
            )
        if adata is None and config.data.file is None and not config.data.batch_corrected:
            raise DataError("For an in-memory run, pass the cells used for training to evaluate().")
        # Check first. Loading cells without a saved split would create a new one.
        signature = results.input_signature(config, adata)
        verified = results.verify_input(run_dir, signature)
        dataset, held_out = load_cells(config, adata)
        chosen = filter_cells(dataset, scored, "eval", held_out)
        if verified:
            pool = filter_cells(dataset, config, "train", held_out)
            split = split_evidence(config, pool.obs, chosen.obs)
        else:
            split["test_unit"] = "unknown"
    else:
        if adata is not None:
            raise DataError(
                "Pass either the original cells as adata or an external cohort as data."
            )
        query = _external_cells(run_dir, data, scored, layer)
        chosen = filter_cells(query, scored, "eval")
        if preprocessor.layer:
            chosen = transform_counts(run_dir, chosen)

    out_dir = evaluation_dir(run_dir, data=data, **cells)
    label = None if out_dir == run_dir else out_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    scores = _score(run_dir, out_dir, scored, preprocessor, model, chosen, split)
    if label is None:
        if config.evaluation.shap:
            from .. import interpret

            interpret.explain(run_dir, adata)
        results.write_summary(run_dir.parent, signature=signature if verified else None)
    else:
        logger.info("Wrote this evaluation to %s", out_dir)
    return scores


def _external_cells(
    run_dir: Path, data: str | Path | ad.AnnData, config: Config, layer: str | None
) -> ad.AnnData:
    """Read an external matrix without overriding the run selector or its saved split."""
    if not isinstance(data, ad.AnnData):
        source = config.data.file
        if not Path(data).is_file():
            raise DataError(f"External file {data} does not exist")
        if source is not None and source.is_file() and source.samefile(data):
            raise DataError("This is the training file. Omit data to evaluate only held-out cells.")
        data = ad.read_h5ad(data)
    query = _query_matrix(data, config, layer)
    record = run_dir / RUN_FILE
    original = _read_json(record).get("expression_signature") if record.is_file() else None
    if original and original == expression_signature(query):
        raise DataError(
            "This is a copy of the training matrix. Omit data to evaluate only held-out cells."
        )
    return query


def _other_dataset(config: Config, data: str | Path | ad.AnnData) -> Config:
    in_memory = isinstance(data, ad.AnnData)
    return config.with_overrides(
        {
            "data.file": None if in_memory else str(data),
            "data.name": "other-data" if in_memory else None,
            "data.batch_corrected": False,
        }
    )


def evaluation_dir(
    run_dir: str | Path, *, data: str | Path | ad.AnnData | None = None, **cells: Any
) -> Path:
    """Return the folder an evaluation of ``run_dir`` is written to.

    The run's own evaluation goes in the run folder; one on other cells or
    another dataset goes to ``evaluations/<what was scored>/`` inside it.
    """
    run_dir = Path(run_dir)
    if data is None and not cells:
        return run_dir
    config = load_run_config(run_dir)
    scored = config.with_overrides({CELL_FILTERS[k]: v for k, v in cells.items()})
    if data is None:
        return run_dir / "evaluations" / results.cells_label(scored)
    other = _other_dataset(scored, data)
    filters = results.cells_label(other)
    suffix = "" if filters == "all-cells" else f"-{filters}"
    return run_dir / "evaluations" / f"{io.dataset_name(other)}{suffix}"


def _measure(
    run_dir: Path,
    config: Config,
    preprocessor: Preprocessor,
    cells: ad.AnnData,
    y_true: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, Any]:
    """Score predictions, with the baselines that say whether the score is worth anything."""
    task, classes = config.model.task, preprocessor.classes
    scores = evaluation.score(y_true, predictions, task, classes)
    scores["n_cells"] = len(y_true)
    if task == "classification" and classes is not None:
        expected = evaluation.expected_value(predictions, classes)
        if expected is not None:
            truth = np.asarray([float(label) for label in classes])[y_true]
            scores["expected_value_mae"] = float(np.abs(expected - truth).mean())
    if config.evaluation.baselines:
        scores["baselines"] = evaluation.baseline_metrics(
            _read_json(run_dir / RUN_FILE)["train_targets"],
            y_true,
            task,
            classes,
            config.seed,
        )
        if (run_dir / DEPTH_BASELINE_FILE).exists():
            scores["baselines"]["sequencing_depth"] = evaluation.score_depth_baseline(
                joblib.load(run_dir / DEPTH_BASELINE_FILE), cells.X, y_true, task, classes
            )
    return scores


def _score_groups(
    out_dir: Path,
    config: Config,
    preprocessor: Preprocessor,
    cells: ad.AnnData,
    y_true: np.ndarray,
    predictions: np.ndarray,
) -> None:
    """Score each value of ``evaluation.group_by`` on its own, and plot them."""
    missing = [name for name in config.evaluation.group_by if name not in cells.obs]
    if missing:
        raise DataError(f"evaluation.group_by: {missing} not in .obs")
    task, classes = config.model.task, preprocessor.classes
    by_group = evaluation.scores_by_group(
        cells.obs[list(config.evaluation.group_by)], y_true, predictions, task, classes
    )
    by_group.to_csv(out_dir / GROUP_METRICS_FILE, index=False)
    if config.evaluation.plots:
        (out_dir / "plots").mkdir(exist_ok=True)
        metric = "accuracy" if task == "classification" else "mae"
        for column in config.evaluation.group_by:
            path = out_dir / "plots" / f"{metric}_by_{column}.png"
            plots.group_scores(by_group, column, metric, path)


def _plot_scores(
    out_dir: Path,
    config: Config,
    classes: tuple[str, ...] | None,
    scores: dict[str, Any],
    table: pd.DataFrame,
    y_true: np.ndarray,
    predictions: np.ndarray,
) -> None:
    """Draw the figures that describe how an evaluation went."""
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    if classes is None:
        plots.predicted_vs_true(
            y_true, predictions, config.data.target, plot_dir / "predicted_vs_true.png"
        )
        return
    plots.confusion_matrix(scores["confusion_matrix"], classes, plot_dir / "confusion_matrix.png")
    plots.roc_curves(y_true, predictions, classes, plot_dir / "roc_curves.png")
    target = config.data.target
    if f"expected_{target}" in table:
        # The plot wants the true label beside the prediction; the table that was
        # written out does not carry it, so the column goes on a copy.
        labelled = table.assign(**{target: np.asarray(classes)[y_true]})
        plots.expected_by_true(
            labelled, target, classes, plot_dir / f"expected_{target}_by_true_{target}.png"
        )


def _score(
    run_dir: Path,
    out_dir: Path,
    config: Config,
    preprocessor: Preprocessor,
    model: Model,
    cells: ad.AnnData,
    split: dict[str, Any],
) -> dict[str, Any]:
    """Score ``cells`` and write metrics, predictions and plots to ``out_dir``."""
    y_true = preprocessor.labels(cells)
    predictions = model.predict(preprocessor.features(cells))

    scores = _measure(run_dir, config, preprocessor, cells, y_true, predictions)
    scores["split"] = split
    if config.evaluation.group_by:
        _score_groups(out_dir, config, preprocessor, cells, y_true, predictions)
    _write_json(out_dir / METRICS_FILE, scores)
    table = prediction_table(cells, predictions, preprocessor)
    table.to_csv(out_dir / PREDICTIONS_FILE)
    if config.evaluation.plots:
        _plot_scores(out_dir, config, preprocessor.classes, scores, table, y_true, predictions)
    return scores


def prediction_table(
    cells: ad.AnnData, predictions: np.ndarray, preprocessor: Preprocessor
) -> pd.DataFrame:
    """Per-cell predictions next to the cells' own metadata.

    The table is indexed by cell name and built from the same filtered cells
    that were scored, so every row's metadata belongs to that row's prediction.
    """
    table: pd.DataFrame = cells.obs.copy()
    if preprocessor.classes is None:
        table["predicted"] = predictions
        return table
    classes = np.asarray(preprocessor.classes)
    table["predicted"] = classes[predictions.argmax(axis=1)]
    expected = evaluation.expected_value(predictions, preprocessor.classes)
    if expected is not None:
        table[f"expected_{preprocessor.target}"] = expected
    for index, name in enumerate(classes):
        table[f"probability_{name}"] = predictions[:, index]
    return table


def _query_matrix(cells: ad.AnnData, config: Config, layer: str | None) -> ad.AnnData:
    chosen = io.select_expression(
        cells, config.data.layer if layer is None else layer, explicit=True
    )
    require_ids(chosen)
    return chosen


def predict(
    run_dir: str | Path,
    adata: ad.AnnData,
    device: str = "auto",
    *,
    missing_genes: MissingGenes = "error",
    layer: str | None = None,
) -> pd.DataFrame:
    """Apply a trained run to any cells, without needing their true labels.

    The cells are used as given: the run's cell filters are not applied, and
    genes may be in any order.

    Parameters
    ----------
    run_dir
        The trained run.
    adata
        Cells to score.
    device
        Where to run the model.
    missing_genes
        ``"error"`` refuses a dataset that lacks any gene the model was
        trained on. ``"zero"`` treats absent genes as undetected. Check gene
        identifiers and the effect on predictions before using this option.
    layer
        Use X, raw or a named query layer. Defaults to the saved training layer.
    """
    config, preprocessor, model = load_run(run_dir, device)
    adata = _query_matrix(adata, config, layer)
    data = transform_counts(Path(run_dir), adata) if preprocessor.layer else adata
    features = preprocessor.features(data, missing_genes)
    return prediction_table(adata, model.predict(features), preprocessor)
