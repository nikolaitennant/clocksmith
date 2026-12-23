"""Per-gene attributions with SHAP."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from . import pipeline, plots, results
from ._typing import Matrix
from .config import Config
from .data import io
from .data.prepare import Preprocessor, filter_cells, training_rows
from .errors import ClocksmithError, DataError
from .files import IMPORTANCE_FILE, PREPROCESSOR_FILE, RUN_FILE, SHAP_FILE
from .models.files import SHAPE_FILE, SKLEARN_FILE, WEIGHTS_FILE, XGBOOST_FILE

logger = logging.getLogger(__name__)


MODEL_FILES = (WEIGHTS_FILE, SHAPE_FILE, SKLEARN_FILE, XGBOOST_FILE)


def _input_signature(config: Config, adata: ad.AnnData | None) -> str:
    if adata is None and config.data.file is None and not config.data.batch_corrected:
        raise DataError("For an in-memory run, pass the cells used for training to explain().")
    return results.input_signature(config, adata)


def _verify_input(run_dir: Path, signature: str) -> None:
    record = run_dir / RUN_FILE
    expected = (
        json.loads(record.read_text("utf8")).get("input_signature") if record.is_file() else None
    )
    if not expected:
        logger.warning(
            "No original input signature for %s. Verify the source and split.", run_dir.name
        )
    elif expected != signature:
        raise DataError(
            "The data or split changed. Restore the original inputs to explain this run."
        )


def _cache_key(run_dir: Path, config: Config, adata: ad.AnnData | None) -> str:
    """Identify what SHAP values depend on: model, preprocessing, cells and settings."""
    digest = hashlib.sha256()
    for name in sorted(MODEL_FILES):
        if (run_dir / name).exists():
            digest.update((run_dir / name).read_bytes())
    digest.update((run_dir / PREPROCESSOR_FILE).read_bytes())
    signature = _input_signature(config, adata)
    _verify_input(run_dir, signature)
    settings = {
        "format": 4,
        "input_signature": signature,
        "holdout": config.to_dict()["holdout"],
        "validation_fraction": config.training.validation_fraction,
        "background": config.evaluation.shap_background,
        "cells": config.evaluation.shap_cells,
        "seed": config.seed,
        "data": config.to_dict()["data"],
    }
    digest.update(json.dumps(settings, sort_keys=True, default=str).encode())
    return digest.hexdigest()


def _dense(x: Matrix) -> np.ndarray:
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def _sample(n_rows: int, size: int, rng: np.random.Generator) -> np.ndarray:
    return np.sort(rng.choice(n_rows, size=min(size, n_rows), replace=False))


def _shap_values(model: Any, background: np.ndarray, cells: np.ndarray, seed: int) -> np.ndarray:
    """SHAP values as ``(n_cells, n_genes, n_outputs)`` for any supported model."""
    try:
        import shap
    except ImportError as error:
        raise ClocksmithError(
            "Gene attributions need the shap package: pip install 'clocksmith[shap]'"
        ) from error

    if hasattr(model, "network"):
        import torch

        network = model.network.cpu().eval()
        explainer = shap.GradientExplainer(network, torch.from_numpy(background))
        values = explainer.shap_values(torch.from_numpy(cells), rseed=seed)
    else:
        # We already sampled the training cells. SHAP's default masker samples again.
        reference = shap.maskers.Independent(background, max_samples=len(background))
        if model.name in {"logistic", "ridge", "lasso", "elastic_net"}:
            values = shap.LinearExplainer(model.estimator, reference).shap_values(cells)
        elif model.name == "ordinal":
            # Explain each fitted logit before the monotonic probability projection.
            values = [
                shap.LinearExplainer(threshold, reference).shap_values(cells)
                for threshold in model.estimator.models
            ]
        else:
            try:
                tree = shap.TreeExplainer(
                    model.estimator, data=reference, feature_perturbation="interventional"
                )
            except ValueError as error:
                # Older SHAP tries to parse XGBoost's vector base score as a scalar.
                vector_score = str(error).startswith("could not convert string to float: '[")
                if model.name != "xgboost" or not vector_score:
                    raise
                raise ClocksmithError(
                    "SHAP cannot read this XGBoost model's vector base score. "
                    'Use a NumPy 2 environment and run python -m pip install "shap>=0.50".'
                ) from error
            values = tree.shap_values(cells)

    # Older SHAP returns one array per output; newer returns them stacked last.
    values = np.stack(values, axis=-1) if isinstance(values, list) else np.asarray(values)
    return values[..., np.newaxis] if values.ndim == 2 else values


def _summarize(
    values: np.ndarray, n_cells: int, prep: Preprocessor, config: Config
) -> pd.DataFrame:
    outputs = list(prep.classes or [config.data.target])
    if config.model.name == "ordinal":
        outputs = [f"above_{label}" for label in outputs[:-1]]
    elif values.shape[-1] == 1 and len(outputs) == 2:
        # Binary classifiers explained on a single margin output.
        outputs = outputs[-1:]
    if values.shape != (n_cells, len(prep.genes), len(outputs)) or not np.isfinite(values).all():
        raise ClocksmithError("SHAP values must be finite and match the fitted model dimensions.")
    importance = pd.DataFrame(
        np.abs(values).mean(axis=0, dtype=np.float64),
        index=pd.Index(prep.genes, name="gene"),
        columns=outputs,
    )
    return importance.loc[importance.mean(axis=1).sort_values(ascending=False).index]


def explain(run_dir: str | Path, adata: ad.AnnData | None = None) -> pd.DataFrame:
    """Attribute a run's held-out predictions to genes.

    The SHAP background is drawn from the cells the model was trained on and
    the explained cells from the held-out set; how many of each is set by
    ``evaluation.shap_background`` and ``evaluation.shap_cells``. ``adata``
    is needed only for a run trained on cells passed from memory.

    Writes ``shap_values.npz`` (the raw values with their gene, cell and
    output names), ``gene_importance.csv`` and one summary plot per class
    into the run directory. The values are reused on later calls as long as
    the model, its preprocessing, the held-out cells and the SHAP settings
    are unchanged, since computing them is slow.

    Returns
    -------
    pandas.DataFrame
        Mean absolute SHAP value of every gene (rows) for every class, or for
        the single regression output (columns), sorted by overall importance.
        Ordinal columns are threshold logits before probability projection.
    """
    run_dir = Path(run_dir)
    config, preprocessor, model = pipeline.load_run(run_dir)
    key = _cache_key(run_dir, config, adata)
    table = run_dir / IMPORTANCE_FILE
    if (run_dir / SHAP_FILE).exists() and table.exists():
        with np.load(run_dir / SHAP_FILE) as saved:
            if (
                "key" in saved
                and str(saved["key"]) == key
                and "table_sha256" in saved
                and str(saved["table_sha256"]) == hashlib.sha256(table.read_bytes()).hexdigest()
            ):
                logger.info("Reused the SHAP values in %s", run_dir / SHAP_FILE)
                # Parse decimal strings once so close rankings survive a CSV round trip.
                cached = pd.read_csv(table, keep_default_na=False, dtype=str)
                return cached.set_index("gene").astype(float)
    rng = np.random.default_rng(config.seed)
    dataset, is_held_out = pipeline.load_cells(config, adata)

    training = filter_cells(dataset, config, "train", is_held_out)
    train_rows, _ = training_rows(training, config)
    chosen = train_rows[_sample(len(train_rows), config.evaluation.shap_background, rng)]
    background = _dense(preprocessor.features(training[chosen]))

    held_out = filter_cells(dataset, config, "eval", is_held_out)
    held_out = held_out[_sample(held_out.n_obs, config.evaluation.shap_cells, rng)]
    cells = _dense(preprocessor.features(held_out))

    logger.info("Explaining %d cells against %d background cells", len(cells), len(background))
    values = _shap_values(model, background, cells, config.seed)
    importance = _summarize(values, len(cells), preprocessor, config)
    outputs = list(importance.columns)
    # A copied or edited CSV can otherwise silently change a cached gene ranking.
    csv = importance.to_csv().encode("utf8")

    np.savez_compressed(
        run_dir / SHAP_FILE,
        values=values.astype(np.float32),
        genes=np.asarray(preprocessor.genes),
        cells=held_out.obs_names.to_numpy(dtype=str),
        background=training.obs_names[chosen].to_numpy(dtype=str),
        outputs=np.asarray(outputs),
        key=np.asarray(key),
        table_sha256=np.asarray(hashlib.sha256(csv).hexdigest()),
    )
    if config.evaluation.plots:
        (run_dir / "plots").mkdir(exist_ok=True)
        for k, output in enumerate(outputs):
            plots.shap_summary(
                values[:, :, k],
                cells,
                list(preprocessor.genes),
                f"{config.data.target} {output}" if preprocessor.classes else str(output),
                run_dir / "plots" / f"shap_{output}.png",
            )
    table.write_bytes(csv)
    if config.evaluation.plots:
        plots.gene_importance(importance, run_dir / "plots" / "gene_importance.png")
    return importance


@dataclass(frozen=True)
class ExplanationPanel:
    """Mean absolute SHAP tables by run and the two shared sets of cell IDs."""

    importance: dict[str, pd.DataFrame]
    background: tuple[str, ...]
    cells: tuple[str, ...]


def _panel_ids(
    obs: pd.DataFrame,
    strata: Sequence[str],
    per_group: int,
    seed: int,
    include: Mapping[str, Sequence[str]],
) -> pd.Index:
    for column, levels in include.items():
        if column not in obs or isinstance(levels, str) or not levels:
            raise DataError("Supply a known column and a list of levels for each panel filter")
        obs = obs[obs[column].astype(str).isin(levels)]
    if obs.empty or any(k not in obs or obs[k].isna().any() for k in strata):
        raise DataError("Shared panels require eligible cells with complete stratum labels")
    if not strata:
        if len(obs) < per_group:
            raise DataError("Insufficient shared cells for the requested panel")
        return obs.sample(n=per_group, random_state=seed).index
    groups = obs.groupby(list(strata), observed=True)
    if groups.size().min() < per_group:
        raise DataError("Insufficient shared cells in at least one stratum. Reduce per_group.")
    return groups.sample(n=per_group, random_state=seed).index


def explain_replicates(
    runs: Mapping[str, str | Path],
    *,
    adata: ad.AnnData | None = None,
    strata: Sequence[str] = (),
    per_group: int = 16,
    include: Mapping[str, Sequence[str]] | None = None,
    seed: int = 42,
    explainer_seed: int = 42,
) -> ExplanationPanel:
    """Explain repeated fits on one fixed panel, leaving saved runs untouched.

    Use distinct runs from the same dataset directory, with the same target,
    training filters and held-out split. Select the background from the
    intersection of training rows after excluding validation rows in each fit.
    Sample the same number per observed stratum in the background and test
    panels. The optional include filter applies to both panels. Without strata,
    per_group is the size of each entire panel. Pass the original in-memory
    data when appropriate. Use ranking_stability on the returned importance tables.
    """
    if (
        len({Path(p).resolve() for p in runs.values()}) != len(runs)
        or len(runs) < 2
        or per_group < 1
        or isinstance(strata, str)
        or len(set(strata)) != len(strata)
    ):
        raise DataError("Choose distinct runs, a positive panel size and unique stratum columns")
    configs = {k: pipeline.load_run_config(p) for k, p in runs.items()}
    first = next(iter(configs.values()))
    if first.data.batch_corrected:
        raise DataError("Shared explanation panels require the original expression matrix")
    signatures: dict[tuple[Path | None, Path | None], str] = {}
    for k, cfg in configs.items():
        if (cfg.data, cfg.holdout, cfg.model.task, io.dataset_dir(cfg)) != (
            first.data,
            first.holdout,
            first.model.task,
            io.dataset_dir(first),
        ):
            raise DataError("Choose runs with the same dataset, split, filters and prediction task")
        # The same counts and split can cover many seeds. Hash each set of input files once.
        key = cfg.genes.sex_genes, cfg.genes.autosomal_genes
        if key not in signatures:
            signatures[key] = _input_signature(cfg, adata)
        _verify_input(Path(runs[k]), signatures[key])
    dataset, mask = pipeline.load_cells(first, adata)
    common = set(dataset.obs_names)
    for cfg in configs.values():
        training = filter_cells(dataset, cfg, "train", mask)
        train_rows, _ = training_rows(training, cfg)
        common.intersection_update(training.obs_names[train_rows])
    held = filter_cells(dataset, first, "eval", mask)
    obs = dataset.obs
    bg = _panel_ids(obs.loc[obs.index.isin(common)], strata, per_group, seed, include or {})
    test = _panel_ids(held.obs, strata, per_group, seed, include or {})
    if not obs.index.is_unique or len(bg.intersection(test)):
        raise DataError("Panels must have unique and disjoint cell IDs")
    for column, levels in (include or {}).items():
        if any(not set(levels) <= set(obs.loc[ids, column].astype(str)) for ids in (bg, test)):
            raise DataError("A requested level is missing in a panel")
    if strata:

        def groups(ids: pd.Index) -> set[tuple[Any, ...]]:
            return set(obs.loc[ids, list(strata)].itertuples(index=False, name=None))

        if groups(bg) != groups(test):
            raise DataError("Training and held-out panels have different strata")
    tables = {}
    for k, path in runs.items():
        config, prep, model = pipeline.load_run(path, device="cpu")
        background = _dense(prep.features(dataset[bg]))
        cells = _dense(prep.features(dataset[test]))
        values = _shap_values(model, background, cells, explainer_seed)
        tables[k] = _summarize(values, len(cells), prep, config)
    return ExplanationPanel(tables, tuple(bg), tuple(test))
