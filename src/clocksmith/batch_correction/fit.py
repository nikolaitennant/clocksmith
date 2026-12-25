"""Batch correction with scVI.

An scVI model is trained on the training cells only. Corrected expression for
a cell is what the model expects it to express, averaged over every batch, under
the assumptions of the fitted model. Evaluation cells
are passed through the trained model without updating it.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np

from ..config import Config
from ..data import io
from ..data.holdout import held_out_mask, with_groups
from ..data.prepare import SCVI_LAYER, filter_cells, target_values, training_rows
from ..eda import confounders
from ..errors import ClocksmithError, DataError
from .frozen import STAMP, TRANSFORM, fingerprint, freeze_scvi, transform_counts

logger = logging.getLogger(__name__)

LATENT_KEY = "X_scVI"
CHUNK = 4096
_ACCELERATORS = {"auto": "auto", "cpu": "cpu", "cuda": "gpu", "mps": "mps"}


def _corrected_expression(
    model: Any, adata: ad.AnnData, batches: list[str], library_size: float
) -> np.ndarray:
    """Decode every cell as if it came from each batch in turn, and average."""
    corrected = np.empty(adata.shape, dtype=np.float32)
    for start in range(0, adata.n_obs, CHUNK):
        rows = np.arange(start, min(start + CHUNK, adata.n_obs))
        corrected[rows] = model.get_normalized_expression(
            adata,
            indices=rows,
            transform_batch=batches,
            library_size=library_size,
            return_numpy=True,
        )
    return corrected


def _training(config: Config, cells: ad.AnnData, held_out: np.ndarray) -> ad.AnnData:
    pool = filter_cells(cells, config, "train", held_out)
    rows, _ = training_rows(pool, config)
    return pool[rows]


def _signature(config: Config, train: ad.AnnData) -> str:
    digest = hashlib.sha256()
    column = config.batch_correction.batch_column
    for value in (column, *train.obs_names, *train.var_names, *target_values(train, column)):
        raw = str(value).encode()
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)
    return digest.hexdigest()


def _settings(config: Config) -> str:
    settings = {"seed": config.seed, "correction": config.to_dict()["batch_correction"]}
    return json.dumps(settings, sort_keys=True)


def verify_correction(config: Config, cells: ad.AnnData, held_out: np.ndarray) -> None:
    """Reject corrected layers fitted on a different selection of training cells."""
    expected = _signature(config, _training(config, cells, held_out))
    if cells.uns.get("clocksmith_scvi_training") != expected:
        raise DataError(
            "The corrected layer has missing or mismatched training IDs. "
            "Run clocksmith batch-correct again with this seed, split and cell selection."
        )
    stamp = cells.uns.get("clocksmith_scvi_settings")
    if stamp is not None and stamp != _settings(config):
        raise DataError(
            "The corrected layer used different scVI settings. "
            "Run clocksmith batch-correct again with the current configuration."
        )


def _store_expression(
    config: Config, cells: ad.AnnData, train: ad.AnnData, batches: list[str], model: Any
) -> None:
    settings = config.batch_correction
    folder = io.dataset_dir(config)
    folder.mkdir(parents=True, exist_ok=True)
    if settings.portable:
        frozen = folder / TRANSFORM
        freeze_scvi(
            model, train.var_names, len(batches), settings.library_size, train.X[:64], frozen
        )
        cells.uns[STAMP] = fingerprint(frozen)
        cells.layers[SCVI_LAYER] = transform_counts(folder, cells).layers[SCVI_LAYER]
    else:
        cells.uns.pop(STAMP, None)
        cells.layers[SCVI_LAYER] = _corrected_expression(
            model, cells, batches, settings.library_size
        )


def batch_correct(config: Config, adata: ad.AnnData | None = None) -> Path:
    """Write a batch-corrected copy of a dataset.

    The scVI fit excludes filtered, validation and test cells. It is then
    applied to every cell without refitting. The copy keeps the counts in
    ``.X`` and adds the corrected expression as the ``scvi_normalized`` layer
    and the latent space as ``.obsm["X_scVI"]``. Train on it with
    ``data.batch_corrected: true``.

    If the batch column also separates the classes being predicted (each age
    sequenced in its own batch, say), correction removes that part of the
    signal along with the batch effect. A warning is logged when that is so.

    Parameters
    ----------
    config
        Names the dataset and gives the ``batch_correction`` settings.
    adata
        Cells already in memory, used instead of reading ``data.file``.

    Returns
    -------
    Path
        The corrected copy, ``batch_corrected.h5ad`` in the dataset's results folder.
    """
    try:
        import scvi
    except ImportError as error:
        raise ClocksmithError(
            "Batch correction needs scvi-tools: pip install 'clocksmith[batch-correction]'"
        ) from error

    original = config.with_overrides({"data.batch_corrected": False})
    cells = with_groups(io.load(original, adata), original).copy()
    held_out = held_out_mask(original, cells)
    settings = config.batch_correction
    column = settings.batch_column
    if settings.portable and (not np.isfinite(settings.library_size) or settings.library_size <= 0):
        raise DataError("Portable scVI requires a positive finite library size")
    if column not in cells.obs:
        raise DataError(
            f"batch_correction.batch_column is '{column}', which is not in .obs. "
            f"Available: {list(cells.obs.columns)}"
        )
    if column == config.data.target:
        raise DataError("Batch column equals the prediction target. Choose a technical batch.")
    target_values(cells, column)
    train = _training(original, cells, held_out).copy()
    cells.uns["clocksmith_scvi_training"] = _signature(config, train)
    cells.uns["clocksmith_scvi_n_train"] = train.n_obs
    cells.uns["clocksmith_scvi_settings"] = _settings(config)
    batches = sorted(train.obs[column].astype(str).unique())
    unseen = sorted(set(cells.obs[column].astype(str)) - set(batches))
    if unseen:
        raise DataError(
            f"Held-out cells have '{column}' values that no training cell has: {unseen}. "
            "scVI cannot correct a batch it was not trained on."
        )

    target = config.data.target
    if target in train.obs and column != target:
        isolated = confounders(train.obs[[target, column]], target)["isolates"].get(column, "")
        if isolated:
            logger.warning(
                "'%s' separates %s %s from the rest, so correcting for it also removes "
                "whatever distinguishes those cells biologically.",
                column,
                target,
                isolated,
            )

    if len(batches) < 2:
        raise DataError("Batch correction needs at least two training batches")
    scvi.settings.seed = config.seed
    columns = list(cells.obs.columns)
    scvi.model.SCVI.setup_anndata(train, batch_key=column)
    model = scvi.model.SCVI(
        train,
        n_latent=settings.n_latent,
        n_hidden=settings.n_hidden,
        n_layers=settings.n_layers,
        dropout_rate=settings.dropout,
    )
    model.train(
        max_epochs=settings.max_epochs,
        early_stopping=True,
        accelerator=_ACCELERATORS.get(config.device, "auto"),
    )

    cells.obsm[LATENT_KEY] = model.get_latent_representation(cells)
    _store_expression(config, cells, train, batches, model)
    # Drop the bookkeeping scVI adds, so the copy matches the original's metadata.
    cells.obs = cells.obs[columns]
    cells.uns.pop("_scvi_uuid", None)
    cells.uns.pop("_scvi_manager_uuid", None)

    path = io.dataset_dir(config) / io.BATCH_CORRECTED_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    cells.write_h5ad(path)
    logger.debug("Wrote %s", path)
    return path
