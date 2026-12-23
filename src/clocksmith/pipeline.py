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

from __future__ import annotations

import json
import logging
import platform
import random
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import anndata as ad
import joblib
import numpy as np
import pandas as pd
import yaml

from . import evaluation, plots, results
from ._version import __version__
from .config import Config, load_config
from .data import io
from .data.checks import inspect_cells
from .data.genes import select_genes
from .data.holdout import held_out_mask, split_evidence, with_groups
from .data.prepare import (
    MissingGenes,
    Preprocessor,
    filter_cells,
    training_rows,
)
from .data.quality import expression_signature, require_ids
from .errors import ConfigError, DataError

# The names themselves live in clocksmith.files; they are imported here because
# this module's docstring describes the folder they make up.
from .files import (
    CONFIG_FILE,
    DEPTH_BASELINE_FILE,
    GROUP_METRICS_FILE,
    HISTORY_FILE,
    METRICS_FILE,
    PREDICTIONS_FILE,
    PREPROCESSOR_FILE,
    RUN_FILE,
)
from .frozen import STAMP, TRANSFORM, transform_counts
from .frozen import fingerprint as transform_fingerprint
from .models.base import Model, build_model, load_model

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainResult:
    """What :func:`train` produced.

    Attributes
    ----------
    run_dir
        The directory holding the model and its records.
    validation
        Scores on the validation cells held out of training.
    evaluation
        Scores on the held-out evaluation file, or ``None`` when evaluation
        was skipped.
    """

    run_dir: Path
    validation: dict[str, Any]
    evaluation: dict[str, Any] | None


def _write_json(path: Path, content: Any) -> None:
    path.write_text(json.dumps(content, indent=2), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _versions(*packages: str) -> dict[str, str]:
    """Installed versions of ``packages``, skipping any that are absent."""
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return versions


def find_run(
    data: str | Path | Config | None = None,
    run: str | Path | None = None,
    *,
    settings: Mapping[str, Any] | None = None,
    **shortcuts: Any,
) -> Path:
    """Resolve a run folder: a path, a run name, ``"latest"`` or ``"best"``.

    Examples
    --------
    >>> clocksmith.find_run("cells.h5ad", "best", sex="male")  # doctest: +SKIP

    Parameters
    ----------
    data
        The dataset's ``.h5ad`` file or a config, as given to :func:`train`.
    run
        A path to a run folder, a run name, ``"latest"`` or ``None`` for the
        newest run, or ``"best"``.
    settings, **shortcuts
        As for :func:`train`. They say which runs ``best`` chooses among:
        those with the same target and cells.
    """
    config, _ = _resolve(data, None, None, settings, shortcuts)
    return results.find_run(config, run)


def load_run_config(run_dir: str | Path) -> Config:
    """Return the configuration a run was trained with."""
    text = (Path(run_dir) / CONFIG_FILE).read_text("utf-8")
    return Config.from_dict(yaml.safe_load(text))


def load_run(run_dir: str | Path, device: str = "auto") -> tuple[Config, Preprocessor, Model]:
    """Load the configuration, preprocessor and model stored in a run directory.

    Parameters
    ----------
    run_dir
        A directory written by :func:`train`.
    device
        Where a neural model should run. The device it was trained on is not
        assumed, so a model trained on a GPU loads on a machine without one.
    """
    run_dir = Path(run_dir)
    config = load_run_config(run_dir)
    preprocessor = Preprocessor.load(run_dir / PREPROCESSOR_FILE)
    return config, preprocessor, load_model(run_dir, config.with_overrides({"device": device}))


SHORTCUTS = {
    "target": "data.target",
    "model": "model.name",
    "task": "model.task",
    "sex": "data.sex",
    "cell_type": "data.cell_type",
    "where": "data.where",
    "dataset": "data.name",
    "epochs": "training.epochs",
    "seed": "seed",
    "device": "device",
    "output": "output.root",
}


def _resolve(
    data: str | Path | ad.AnnData | Config | None,
    config: Config | None,
    preset: str | None,
    settings: Mapping[str, Any] | None,
    shortcuts: Mapping[str, Any],
) -> tuple[Config, ad.AnnData | None]:
    """Combine the ways of describing a run into one config, and the cells if given."""
    if isinstance(data, Config):
        config, data = data, None
    if config is not None and preset is not None:
        raise ConfigError("Give either a config or a preset, not both")
    unknown = sorted(set(shortcuts) - set(SHORTCUTS))
    if unknown:
        raise ConfigError(
            f"Unknown setting {unknown[0]!r}. Use one of {', '.join(SHORTCUTS)}, or "
            "settings={'section.key': value} for any other"
        )
    overrides = {**(settings or {}), **{SHORTCUTS[k]: v for k, v in shortcuts.items()}}
    if isinstance(data, str | Path):
        overrides["data.file"] = str(data)
    base = config if config is not None else load_config(preset=preset)
    resolved = base.with_overrides(overrides) if overrides else base
    return resolved, data if isinstance(data, ad.AnnData) else None


def load_cells(config: Config, adata: ad.AnnData | None = None) -> tuple[ad.AnnData, np.ndarray]:
    """Return the dataset (or its batch-corrected copy) and which of its cells are held out."""
    cells = with_groups(io.load(config, adata), config)
    if config.data.target not in cells.obs.columns:
        # Checked before the split is chosen, so a typo leaves nothing behind.
        raise DataError(
            f"data.target is '{config.data.target}', which is not an .obs column. "
            f"Available: {list(cells.obs.columns)}"
        )
    held_out = held_out_mask(config, cells)
    if config.data.batch_corrected:
        from .batch_correction import verify_correction

        verify_correction(config, cells, held_out)
    return cells, held_out


def train(
    data: str | Path | ad.AnnData | Config | None = None,
    *,
    config: Config | None = None,
    preset: str | None = None,
    settings: Mapping[str, Any] | None = None,
    name: str | None = None,
    evaluate_after: bool = True,
    skip_existing: bool = False,
    **shortcuts: Any,
) -> TrainResult:
    """Train a model and record the run.

    Examples
    --------
    >>> clocksmith.train("cells.h5ad", target="age")  # doctest: +SKIP
    >>> clocksmith.train(adata, target="age", model="mlp", sex="male")  # doctest: +SKIP
    >>> clocksmith.train(config)  # doctest: +SKIP

    Parameters
    ----------
    data
        An ``.h5ad`` file, cells already in memory, or a complete config.
    config, preset
        Settings to start from: a config, or a packaged preset such as
        ``"timeflies"``. Defaults to the packaged defaults.
    settings
        Dotted-key settings applied on top, e.g. ``{"cnn.filters": [16]}``.
    name
        Folder name for the run; by default it says what the run predicted,
        on which cells, with which model and when.
    evaluate_after
        Score the model on the held-out cells once trained.
    skip_existing
        If a finished run with exactly these settings is already in the
        dataset's results folder, return it instead of training again. This
        makes a loop of runs safe to rerun after an interruption.
    **shortcuts
        The common settings by name: ``target``, ``model``, ``task``, ``sex``,
        ``cell_type``, ``where``, ``dataset`` (names the results folder),
        ``epochs``, ``seed``, ``device`` and ``output`` (the results root).
    """
    config, adata = _resolve(data, config, preset, settings, shortcuts)
    if skip_existing:
        done = results.find_finished(config, evaluated=evaluate_after, adata=adata)
        if done is not None:
            logger.info("Skipped: an identical run already finished: %s", done.name)
            record = _read_json(done / RUN_FILE)
            scores = _read_json(done / METRICS_FILE) if evaluate_after else None
            return TrainResult(run_dir=done, validation=record["validation"], evaluation=scores)
    _seed_global_generators(config.seed)
    run_dir = results.new_run_dir(config, name)

    prepared = _prepare(config, adata)
    model, history, validation = _fit(config, prepared)
    _write_run(run_dir, config, prepared, model, history, validation)

    # Release the training features before loading dense corrected data for scoring.
    signature = prepared.input_signature
    del prepared, model
    scores = evaluate(run_dir, adata, device=config.device) if evaluate_after else None
    if scores is None:
        results.write_summary(run_dir.parent, signature=signature)
    return TrainResult(run_dir=run_dir, validation=validation, evaluation=scores)


def _seed_global_generators(seed: int) -> None:
    """Seed the generators scanpy and scikit-learn reach for.

    Both fall back on the process-wide generators of ``random`` and ``numpy``
    rather than taking one of their own, so seeding a run means seeding those.
    A library reaching into its caller's process is unfortunate; it is the
    price of a reproducible run here.
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002


@dataclass(frozen=True)
class _Prepared:
    """The cells a run trains on, once chosen, split and preprocessed."""

    cells: ad.AnnData
    preprocessor: Preprocessor
    train_rows: np.ndarray
    x_train: Any
    y_train: np.ndarray
    x_val: Any
    y_val: np.ndarray
    warnings: tuple[str, ...]
    input_signature: str
    expression_signature: str
    split_sha256: str | None


def _prepare(config: Config, adata: ad.AnnData | None) -> _Prepared:
    """Choose the cells and genes for a run, split them, and fit the preprocessing."""
    dataset, held_out = load_cells(config, adata)
    cells = filter_cells(dataset, config, "train", held_out)
    gene_lists = io.read_gene_lists(config) if config.genes.needs_gene_lists else None
    genes = select_genes(
        cells.var_names,
        config.genes,
        gene_lists,
        var=cells.var,
        max_genes=config.data.max_genes,
        seed=config.seed,
    )
    train_rows, validation_rows = training_rows(cells, config)
    # Fitted on the training rows alone, so validation scores are honest.
    training = cells[train_rows]
    report = inspect_cells(training, config)
    preprocessor = Preprocessor.fit(training, config, genes)
    return _Prepared(
        cells=cells,
        preprocessor=preprocessor,
        train_rows=train_rows,
        warnings=report.warnings,
        input_signature=results.input_signature(config, adata),
        expression_signature=expression_signature(dataset),
        split_sha256=results.split_digest(io.dataset_dir(config)),
        x_train=preprocessor.features(training),
        y_train=preprocessor.labels(training),
        x_val=preprocessor.features(cells[validation_rows]),
        y_val=preprocessor.labels(cells[validation_rows]),
    )


def _fit(config: Config, prepared: _Prepared) -> tuple[Model, Any, dict[str, Any]]:
    """Build and fit the model, and score it on the validation cells."""
    classes = prepared.preprocessor.classes
    logger.info(
        "Training %s on %d cells x %d genes (%d validation cells)",
        config.model.name,
        *prepared.x_train.shape,
        len(prepared.y_val),
    )
    model = build_model(config, len(prepared.preprocessor.genes), len(classes) if classes else None)
    history = model.fit(prepared.x_train, prepared.y_train, prepared.x_val, prepared.y_val)
    validation = evaluation.score(
        prepared.y_val, model.predict(prepared.x_val), config.model.task, classes
    )
    return model, history, validation


def _with_absolute_paths(config: Config) -> Config:
    """Return the settings with every path made absolute, so a run travels."""
    paths: dict[str, Any] = {"output.root": config.output.root.absolute()}
    if config.data.file is not None:
        paths["data.file"] = Path(config.data.file).absolute()
    for key in ("sex_genes", "autosomal_genes"):
        if getattr(config.genes, key) is not None:
            paths[f"genes.{key}"] = Path(getattr(config.genes, key)).absolute()
    return config.with_overrides(paths)


def _run_record(
    config: Config, prepared: _Prepared, history: Any, validation: dict[str, Any]
) -> dict[str, Any]:
    """Describe the run for run.json: what it predicted, from what, with which versions."""
    classes = prepared.preprocessor.classes
    record = {
        "created": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "target": config.data.target,
        "task": config.model.task,
        "cells": results.cells_label(config),
        "cohort_key": results.cohort_key(config),
        "include_mixed_sex": config.data.include_mixed_sex,
        "model": config.model.name,
        "input_signature": prepared.input_signature,
        "expression_signature": prepared.expression_signature,
        "split_sha256": prepared.split_sha256,
        "training_warnings": list(prepared.warnings),
        "batch_corrected": config.data.batch_corrected,
        "fingerprint": results.fingerprint(config),
        "clocksmith": __version__,
        "packages": _versions("torch", "scikit-learn", "xgboost", "anndata", "numpy"),
        "python": platform.python_version(),
        "n_train_cells": len(prepared.y_train),
        "n_validation_cells": len(prepared.y_val),
        "n_genes": len(prepared.preprocessor.genes),
        "train_targets": evaluation.summarise_targets(
            prepared.y_train, config.model.task, len(classes) if classes else None
        ),
        "validation": validation,
    }
    if history is not None:
        record["best_epoch"] = history.best_epoch
    return record


def _write_run(
    run_dir: Path,
    config: Config,
    prepared: _Prepared,
    model: Model,
    history: Any,
    validation: dict[str, Any],
) -> None:
    """Write everything that describes a finished run into its folder."""
    run_dir.mkdir(parents=True)
    stored = _with_absolute_paths(config)
    (run_dir / CONFIG_FILE).write_text(yaml.safe_dump(stored.to_dict(), sort_keys=False), "utf-8")
    if config.data.batch_corrected and STAMP in prepared.cells.uns:
        path = io.dataset_dir(config) / TRANSFORM
        if not path.is_file() or transform_fingerprint(path) != prepared.cells.uns[STAMP]:
            raise DataError("Frozen scVI transform missing or changed. Refit the correction.")
        shutil.copyfile(path, run_dir / TRANSFORM)
    prepared.preprocessor.save(run_dir / PREPROCESSOR_FILE)
    if config.genes.version:
        panel = config.genes
        ids = prepared.cells.var_names
        column = prepared.cells.var[panel.annotation] if panel.annotation else None
        _write_json(
            run_dir / "gene-panel.json",
            {
                "version": panel.version,
                "annotation": panel.annotation,
                "types": list(panel.types),
                "requested": list(panel.include),
                "unmatched": sorted(set(panel.include).difference(ids)),
                "unannotated": ids[column.isna() | column.astype(str).str.strip().eq("")].tolist()
                if column is not None
                else [],
                "retained": list(prepared.preprocessor.genes),
            },
        )
    model.save(run_dir)
    if config.evaluation.baselines:
        depth = evaluation.fit_depth_baseline(
            prepared.cells[prepared.train_rows].X, prepared.y_train, config.model.task
        )
        joblib.dump(depth, run_dir / DEPTH_BASELINE_FILE)
    if history is not None:
        _write_json(run_dir / HISTORY_FILE, history.metrics)
        if config.evaluation.plots:
            (run_dir / "plots").mkdir(exist_ok=True)
            plots.training_curves(
                history.metrics,
                history.best_epoch,
                run_dir / "plots" / "training_curves.png",
            )
    _write_json(run_dir / RUN_FILE, _run_record(config, prepared, history, validation))
    logger.debug("Saved run to %s", run_dir)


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
            from . import interpret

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
