"""Fit one model and record its inputs, training history and validation scores."""

from __future__ import annotations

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
import yaml

from .. import evaluation, results
from .._version import __version__
from ..batch_correction.frozen import STAMP, TRANSFORM
from ..batch_correction.frozen import fingerprint as transform_fingerprint
from ..config import Config
from ..data import io
from ..data.checks import inspect_cells
from ..data.genes import select_genes
from ..data.prepare import (
    Preprocessor,
    filter_cells,
    training_rows,
)
from ..data.quality import expression_signature
from ..errors import DataError
from ..files import (
    CONFIG_FILE,
    DEPTH_BASELINE_FILE,
    HISTORY_FILE,
    METRICS_FILE,
    PREPROCESSOR_FILE,
    RUN_FILE,
)
from ..models.base import Model, build_model
from . import plots
from .runs import _read_json, _resolve, _write_json, load_cells
from .scoring import evaluate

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


def _versions(*packages: str) -> dict[str, str]:
    """Installed versions of ``packages``, skipping any that are absent."""
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return versions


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
