"""Choosing the cells held out for evaluation.

The held-out cells are chosen once per dataset, stratified by the target (and
optionally kept together by library or animal), and recorded by name in
``split.json`` in the dataset's results folder. Nothing is copied.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import Config
from ..errors import DataError
from ..files import SPLIT_FILE
from . import io
from .quality import checked_ids, require_ids

logger = logging.getLogger(__name__)


def split_evidence(config: Config, pool: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Count tested IDs also used in fitting or validation, after all cell filters."""
    holdout = config.holdout
    columns = [holdout.group_by] if holdout.group_by else []
    for name in ("donor", "animal", "sample", "library"):
        columns.extend([name, f"{name}_id"])
    groups = {}
    for column in dict.fromkeys(columns):
        try:
            if column in pool and column in test:
                labels = checked_ids(pd.concat([pool[column], test[column]]), column)
            elif (
                column == "library"
                and config.evaluation.library_pattern
                and "library_id" not in pool
            ):
                names = pd.DataFrame(index=pool.index.append(test.index))
                labels = cell_groups(names, column, config.evaluation.library_pattern)
            else:
                continue
        except DataError as error:
            if column == holdout.group_by:
                raise
            logger.warning("Cannot measure overlap for %s. %s", column, error)
            continue
        used = set(labels.iloc[: len(pool)])
        tested = set(labels.iloc[len(pool) :])
        groups[column] = {"tested": len(tested), "shared": len(used & tested)}
    return {
        "test_unit": holdout.group_by or "cell",
        "validation_unit": holdout.group_by if holdout.validation_groups else "cell",
        "weighting": "cell",
        "group_column": next(iter(groups), None),
        "groups": groups,
    }


def stratification_labels(obs: pd.DataFrame, columns: tuple[str, ...]) -> pd.Series:
    """Combine ``columns`` into one label per cell to stratify on.

    When the combination of all columns leaves a group with a single cell,
    which cannot be split, columns are dropped from the right until every
    group has at least two.
    """
    missing = [column for column in columns if column not in obs.columns]
    if missing:
        raise DataError(
            f"Cannot stratify by {missing}: not in .obs. Available: {list(obs.columns)}"
        )
    for n_columns in range(len(columns), 0, -1):
        used = list(columns[:n_columns])
        labels = obs[used].astype(str).agg("|".join, axis=1)
        if labels.value_counts().min() >= 2:
            if n_columns < len(columns):
                logger.warning(
                    "Stratifying by %s only: adding %s leaves groups with a single cell",
                    used,
                    list(columns[n_columns:]),
                )
            return labels
    raise DataError(
        f"Cannot stratify by '{columns[0]}': at least one of its values has a single cell"
    )


def cell_groups(obs: pd.DataFrame, column: str, pattern: str | None) -> pd.Series:
    """Return the group each cell belongs to, for a grouped split.

    The group is ``obs[column]`` when that column exists. Otherwise it is
    whatever the first parenthesised part of ``pattern`` matches in the
    cell's name, which is how atlases that fold the library into the cell
    barcode (``ACGT...-1_library``) are handled.
    """
    if column in obs.columns:
        n_missing = int(obs[column].isna().sum())
        if n_missing:
            raise DataError(
                f"{n_missing} cells have no value in '{column}', so holdout.group_by "
                "cannot place them on either side of the split"
            )
        return checked_ids(obs[column], f"IDs in '{column}'")
    if pattern is None:
        raise DataError(
            f"holdout.group_by is '{column}', which is not in .obs. Available: "
            f"{list(obs.columns)}. If the group is part of each cell's name, set "
            "holdout.group_pattern to extract it."
        )
    groups = obs.index.to_series().str.extract(pattern, expand=True).iloc[:, 0]
    unmatched = (groups.isna() | (groups == "")).to_numpy()
    if unmatched.any():
        raise DataError(
            f"holdout.group_pattern finds no group in {int(unmatched.sum())} cell names, "
            f"for example '{obs.index[unmatched][0]}'"
        )
    return checked_ids(groups.rename(column), f"IDs in '{column}'")


def _grouped_split(
    labels: pd.Series, primary: pd.Series, groups: pd.Series, n_eval: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out whole groups: about ``n_eval`` cells, spread over the strata.

    A group counts towards the stratum most of its cells carry. Within each
    stratum, groups are drawn in random order until that stratum's share of
    ``n_eval`` is as close as whole groups allow, always leaving at least
    one group on each side. A group that is alone in its stratum stays in
    training; if that leaves a value of ``primary``, the first stratification
    column, with no held-out cells, the held-out scores cannot speak for it,
    and a warning says so.
    """
    cells = pd.DataFrame({"label": labels.to_numpy(), "group": groups.to_numpy()})
    by_group = cells.groupby("group", sort=True)["label"]
    sizes = by_group.size()
    stratum = by_group.agg(lambda values: values.mode().iloc[0])

    rng = np.random.default_rng(seed)
    held_out: list[str] = []
    alone: list[str] = []
    for _, members in sizes.groupby(stratum, sort=True):
        if len(members) < 2:
            alone.append(members.index[0])
            continue
        order = rng.permutation(len(members))
        target = n_eval * members.sum() / len(cells)
        # The last group in the draw stays behind for training.
        reached = members.to_numpy()[order].cumsum()[:-1]
        n_taken = int(np.abs(reached - target).argmin()) + 1
        held_out.extend(members.index[order[:n_taken]])

    is_held_out = cells["group"].isin(held_out).to_numpy()
    values = primary.astype(str).to_numpy()
    never_held_out = sorted(set(values) - set(values[is_held_out]))
    if not held_out:
        raise DataError(
            f"No group can be held out: every value of the stratification columns has "
            f"a single group ({alone})"
        )
    unscored = sorted(set(cells["group"][np.isin(values, never_held_out)]))
    if never_held_out:
        # Holding out a lone group would leave its value out of training, which
        # is worse than not scoring that value.
        logger.warning(
            "No held-out cells for %s %s: its groups (%s) are each alone in their "
            "stratum, so they stay in training and the held-out scores say nothing about it",
            primary.name,
            ", ".join(repr(value) for value in never_held_out),
            ", ".join(map(str, unscored)),
        )
    others = [group for group in alone if group not in unscored]
    if others:
        logger.warning(
            "Kept %s in training: each is the only group in its stratum, so it "
            "cannot be on both sides of the split",
            others,
        )
    return np.flatnonzero(~is_held_out), np.flatnonzero(is_held_out)


def split_indices(
    obs: pd.DataFrame,
    n_eval: int,
    stratify_by: tuple[str, ...],
    seed: int,
    groups: pd.Series | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted ``(train, eval)`` row positions for a stratified split.

    With ``groups``, every cell of a group lands on the same side and
    ``n_eval`` is a target rather than an exact count.
    """
    if not 0 < n_eval < len(obs):
        raise DataError(
            f"holdout.n_cells is {n_eval}, but the dataset has {len(obs)} cells; "
            "it must leave cells on both sides of the split"
        )
    labels = stratification_labels(obs, stratify_by)
    if groups is not None:
        return _grouped_split(labels, obs[stratify_by[0]], groups, n_eval, seed)
    n_groups = labels.nunique()
    if min(n_eval, len(obs) - n_eval) < n_groups:
        raise DataError(
            f"holdout.n_cells is {n_eval}, which cannot give every one of the {n_groups} "
            f"groups defined by {list(stratify_by)} a cell on both sides of the split"
        )
    train, held_out = train_test_split(
        np.arange(len(obs)), test_size=n_eval, stratify=labels, random_state=seed
    )
    return np.sort(train), np.sort(held_out)


def with_groups(adata: ad.AnnData, config: Config) -> ad.AnnData:
    """Add the ``holdout.group_by`` column when it is read from the cell names.

    The cells are not copied: the result shares its matrices with ``adata``.
    """
    holdout = config.holdout
    if holdout.group_by is None or holdout.group_by in adata.obs.columns:
        return adata
    groups = cell_groups(adata.obs, holdout.group_by, holdout.group_pattern)
    obs = adata.obs.copy()
    obs[holdout.group_by] = pd.Categorical(groups)
    return ad.AnnData(
        adata.X,
        obs=obs,
        var=adata.var,
        layers={k: v for k, v in adata.layers.items() if k is not None},
        obsm=dict(adata.obsm),
    )


def stratify_columns(config: Config) -> tuple[str, ...]:
    """Return the columns the held-out cells are balanced on: by default, the target."""
    return config.holdout.stratify_by or (config.data.target,)


def _settings(config: Config) -> dict[str, Any]:
    holdout = config.holdout
    return {
        "n_cells": holdout.n_cells,
        "stratify_by": list(stratify_columns(config)),
        "group_by": holdout.group_by,
        "group_pattern": holdout.group_pattern,
        **(
            {
                "test_groups": list(holdout.test_groups),
                "validation_groups": list(holdout.validation_groups),
            }
            if holdout.test_groups
            else {}
        ),
    }


def _explicit_test(config: Config, groups: pd.Series) -> np.ndarray:
    holdout = config.holdout
    reserved = set(holdout.test_groups + holdout.validation_groups)
    present = set(groups)
    if reserved - present:
        raise DataError(f"Unknown held-out groups: {sorted(reserved - present)}")
    if not present - reserved:
        raise DataError("The requested test and validation groups leave no training groups")
    return groups.isin(holdout.test_groups).to_numpy()


def create_holdout(config: Config, adata: ad.AnnData | None = None, *, force: bool = False) -> Path:
    """Choose the cells held out for evaluation, and record them in ``split.json``.

    The choice is made once per dataset and kept, so every model trained on
    the dataset is scored on the same cells. Training does this by itself the
    first time; call it directly to choose differently with ``force=True``.

    Parameters
    ----------
    config
        Names the dataset and gives the ``holdout`` settings.
    adata
        Cells already in memory, used instead of reading ``data.file``.
    force
        Choose again even if the dataset already has a split.

    Returns
    -------
    Path
        The ``split.json`` file.
    """
    path = io.dataset_dir(config) / SPLIT_FILE
    if path.exists() and not force:
        held_out_mask(config, adata if adata is not None else io.load(_original(config)))
        return path

    cells = io.load(_original(config), adata)
    require_ids(cells)
    groups = None
    holdout = config.holdout
    if holdout.group_by is not None:
        groups = cell_groups(cells.obs, holdout.group_by, holdout.group_pattern)
    size = holdout.n_cells
    n_eval = round(size * cells.n_obs) if isinstance(size, float) else size
    if holdout.test_groups and groups is not None:
        held_out = np.flatnonzero(_explicit_test(config, groups))
    else:
        _, held_out = split_indices(
            cells.obs, n_eval, stratify_columns(config), config.seed, groups
        )
    record = {
        "file": str(Path(config.data.file).absolute()) if config.data.file else None,
        "n_cells_in_dataset": cells.n_obs,
        "settings": _settings(config),
        "seed": config.seed,
        "held_out": cells.obs_names[held_out].tolist(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    logger.info(
        "Held out %d of %d cells for evaluation; no model trained on this dataset will "
        "see them (recorded in %s)",
        len(held_out),
        cells.n_obs,
        path,
    )
    return path


def _original(config: Config) -> Config:
    """Return the config pointed at the data itself, not its batch-corrected copy."""
    if not config.data.batch_corrected:
        return config
    return config.with_overrides({"data.batch_corrected": False})


def held_out_mask(config: Config, cells: ad.AnnData) -> np.ndarray:
    """Return which of ``cells`` are held out, choosing them first if need be."""
    path = io.dataset_dir(config) / SPLIT_FILE
    if not path.exists():
        create_holdout(config, cells)
    record = json.loads(path.read_text(encoding="utf-8"))
    names = pd.Index(record["held_out"])
    require_ids(cells)
    if not names.is_unique:
        raise DataError("Cell names must be unique in both the dataset and split.json")
    if record["n_cells_in_dataset"] != cells.n_obs or not names.isin(cells.obs_names).all():
        raise DataError(
            f"{path} was made for a dataset of {record['n_cells_in_dataset']:,} cells "
            f"(from {record['file']}), and these {cells.n_obs:,} cells do not match it. "
            "Give this dataset its own data.name, or choose the held-out cells again with "
            "`clocksmith setup --force` (which makes earlier runs' scores incomparable)."
        )
    stored, wanted = record["settings"], _settings(config)
    mask: np.ndarray = cells.obs_names.isin(names)
    holdout = config.holdout
    if holdout.test_groups or stored.get("test_groups"):
        if stored != wanted or not holdout.group_by:
            raise DataError(
                "Existing split does not match the explicit fold. Use a fresh data.name."
            )
        groups = cell_groups(cells.obs, holdout.group_by, holdout.group_pattern)
        if not np.array_equal(mask, _explicit_test(config, groups)):
            raise DataError(
                "Group membership changed since split.json was written. Use a fresh data.name."
            )
    elif any(stored.get(k) != wanted[k] for k in ("group_by", "group_pattern")):
        raise DataError(
            "The saved split uses different holdout.group_by or group_pattern settings. "
            "Use a fresh data.name to keep both splits."
        )
    elif holdout.group_by:
        groups = cell_groups(cells.obs, holdout.group_by, holdout.group_pattern)
        if groups[mask].isin(groups[~mask]).any():
            raise DataError(
                "Group membership crosses the saved split. Check the IDs and use a fresh data.name."
            )
    if stored != wanted:
        # A preset requesting a fraction may have found a different, older split.
        size = config.holdout.n_cells
        wrong_fraction = isinstance(size, float) and len(names) != round(size * cells.n_obs)
        changed = ", ".join(key for key in wanted if stored.get(key) != wanted[key])
        logger.log(
            logging.WARNING if wrong_fraction else logging.INFO,
            "Kept the existing split in %s (%d held-out cells), made with other %s. "
            "Use a new data.name to choose a fresh split without affecting old runs.",
            path,
            len(names),
            changed,
        )
    return mask
