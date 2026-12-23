"""Grouped outer tests, with a separate validation rotation inside each fit."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Task
from ..data.quality import SUBJECT_IDS, checked_ids
from ..errors import ConfigError, DataError
from .study import Study
from .tuning import InnerFolds, inner_folds

Groups = Sequence[Sequence[str]]


@dataclass(frozen=True)
class Fold:
    """Independent units in one fit."""

    number: int
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    def inner_folds(self, *, n_splits: int = 5, seed: int = 42) -> InnerFolds:
        """Subdivide only this fold's training samples for additional tuning."""
        return inner_folds(self.train, n_splits=n_splits, seed=seed)


def _assign(labels: pd.Series, task: Task, k: int, seed: int) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    groups: list[list[str]] = [[] for _ in range(k)]
    order = labels.iloc[rng.permutation(len(labels))]
    if task == "regression":
        order = pd.to_numeric(order).sort_values(kind="stable")
    else:
        order = order.sort_values(kind="stable")
    for i, key in enumerate(order.index):
        groups[i % k].append(str(key))
    return groups


def _labels(study: Study, task: Task) -> pd.Series:
    if study.sample is None:
        raise DataError(
            "Grouped validation needs sample IDs. Set sample to the animal or donor column."
        )
    if study.recipe == "inspect":
        raise ConfigError("Choose a preprocessing recipe before fitting")
    if task not in ("regression", "classification"):
        raise ConfigError("Choose regression or classification")
    obs = study.cells.obs
    key = obs[study.sample].astype(str)
    target = obs[study.age].astype(str).groupby(key, sort=True)
    if target.nunique().ne(1).any():
        raise DataError(
            "One age per sample is required. Review reused IDs or longitudinal designs."
        )
    labels: pd.Series = target.first()
    if labels.nunique() < 2:
        raise DataError("Training needs at least two different ages")
    if task == "regression" and not np.isfinite(pd.to_numeric(labels, errors="coerce")).all():
        raise DataError("Regression needs numeric ages in a consistent unit")
    if task == "classification" and labels.value_counts().min() < 3:
        raise DataError(
            "Grouped classification needs at least three independent samples per "
            "class. Consider regression for continuous ages."
        )
    return labels


def _check_subjects(study: Study) -> None:
    """Technical replicates must stay together in outer splits, tuning and scoring."""
    source = study.parent if study.parent is not None else study
    obs = source.cells.obs
    if study.aggregation_audit is not None:
        obs = obs.loc[study.aggregation_audit.loc[obs.index, "keep"]]
    for column in obs:
        if str(column).casefold() in SUBJECT_IDS and column != study.sample:
            ids = checked_ids(obs[column], str(column))
            if obs[study.sample].groupby(ids, observed=True).nunique().gt(1).any():
                raise DataError(
                    f"Multiple {study.sample!r} values belong to one {column!r}. "
                    f"Set sample={column!r} so each subject counts once."
                )


def rotations(study: Study, task: Task, folds: int | Groups | None, seed: int) -> list[Fold]:
    """Validate a fixed partition or create a reproducible age-balanced one."""
    labels = _labels(study, task)
    obs = study.cells.obs
    key = obs[study.sample].astype(str)
    if folds is None:
        folds = min(
            5, int(labels.value_counts().min()) if task == "classification" else len(labels)
        )
    if isinstance(folds, int):
        if folds < 3 or folds > len(labels):
            raise DataError(f"Choose between 3 and {len(labels)} folds for this study")
        groups = _assign(labels, task, folds, seed)
    else:
        if isinstance(folds, str) or any(isinstance(g, str) for g in folds):
            raise ConfigError("Expected a list of lists of sample IDs")
        groups = [list(map(str, g)) for g in folds]
    ids = [s for group in groups for s in group]
    if (
        len(groups) < 3
        or not all(groups)
        or len(ids) != len(labels)
        or set(ids) != set(labels.index)
    ):
        raise DataError("Provide at least three nonempty folds covering each sample exactly once")
    _check_subjects(study)
    result = []
    for i, test in enumerate(groups):
        val = groups[(i + 1) % len(groups)]
        train = sorted(set(ids) - set(test) - set(val))
        if labels.loc[train].nunique() < 2 or (
            task == "classification" and set(labels.loc[train]) != set(labels)
        ):
            raise DataError(
                f"Insufficient training ages in fold {i + 1}. Check class coverage and grouping."
            )
        if study.recipe == "scvi":
            batches = obs[study.batch].astype(str)
            if batches.nunique() < 2 or set(batches[key.isin(train)]) != set(batches):
                raise DataError(
                    "scVI needs at least two batches and every batch represented in training "
                    f"fold {i + 1}"
                )
        result.append(Fold(i + 1, tuple(train), tuple(val), tuple(test)))
    return result
