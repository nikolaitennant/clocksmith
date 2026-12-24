"""Resolve run names and configuration, then load the saved inputs and model."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import yaml

from .. import results
from ..config import Config, load_config
from ..data import io
from ..data.holdout import held_out_mask, with_groups
from ..data.prepare import Preprocessor
from ..errors import ConfigError, DataError
from ..files import CONFIG_FILE, PREPROCESSOR_FILE
from ..models.base import Model, load_model


def _write_json(path: Path, content: Any) -> None:
    path.write_text(json.dumps(content, indent=2), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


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
        from ..batch_correction import verify_correction

        verify_correction(config, cells, held_out)
    return cells, held_out
