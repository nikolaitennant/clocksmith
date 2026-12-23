"""Group-preserving assignments for estimators with their own tuning loop."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.quality import checked_ids
from ..errors import DataError


def _ids(samples: Iterable[object]) -> pd.Series:
    if isinstance(samples, str | bytes):
        raise DataError("Supply one training sample ID per row")
    return checked_ids(pd.Series(list(samples), dtype=object))


@dataclass(frozen=True)
class InnerFolds:
    """An explicit partition of training samples, independent of row positions.

    Call split again whenever rows move. Each pair indexes the training
    matrix, never the full study. Fit transformations within each pair.
    """

    groups: tuple[tuple[str, ...], ...]

    def __post_init__(self) -> None:
        if any(isinstance(group, str) for group in self.groups):
            raise DataError("Each fold needs a sequence of sample IDs")
        ids = _ids(key for group in self.groups for key in group)
        if len(self.groups) < 2 or not all(self.groups) or not ids.is_unique:
            raise DataError("Use at least two nonempty groups with each sample in exactly one")
        object.__setattr__(self, "groups", tuple(tuple(sorted(map(str, g))) for g in self.groups))

    def split(self, samples: Iterable[object]) -> list[tuple[np.ndarray, np.ndarray]]:
        """Map every row of the current training matrix to fit and validation indices."""
        ids = _ids(samples)
        if set(ids) != {key for group in self.groups for key in group}:
            raise DataError("Inner folds must match the training samples exactly")
        result = []
        for group in self.groups:
            held = ids.isin(group).to_numpy()
            result.append((np.flatnonzero(~held), np.flatnonzero(held)))
        return result

    def save(self, path: str | Path) -> None:
        """Write one row per training sample, including IDs that look numeric."""
        rows = [(key, i) for i, group in enumerate(self.groups, 1) for key in group]
        pd.DataFrame(rows, columns=["sample", "fold"]).to_csv(path, index=False)

    def order_stability(
        self,
        samples: Iterable[object],
        predict: Callable[[np.ndarray, list[tuple[np.ndarray, np.ndarray]]], pd.Series],
        *,
        repeats: int = 5,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Refit a numeric clock after reversing and shuffling training rows.

        The callback takes a row permutation and inner splits indexing those
        permuted rows. Return one prediction per independent probe, indexed
        by its ID. Keep the probes, model seed and all other choices fixed.
        """
        ids = _ids(samples)
        if not isinstance(repeats, int) or repeats < 0:
            raise DataError("Use a nonnegative shuffle count")
        rng = np.random.default_rng(seed)
        original = np.arange(len(ids))
        runs: dict[str, pd.Series] = {}
        for i in range(repeats + 2):
            if i == 0:
                order, label = original, "original"
            elif i == 1:
                order, label = original[::-1], "reversed"
            else:
                order, label = rng.permutation(original), f"shuffle_{i - 1}"
            pred = predict(order.copy(), self.split(ids.iloc[order]))
            if not isinstance(pred, pd.Series) or pred.empty:
                raise DataError("Return a nonempty series of held-out predictions")
            keys = checked_ids(pred.index.to_series(), "probe IDs")
            if (
                not keys.is_unique
                or keys.isin(ids).any()
                or (runs and set(keys) != set(runs["original"].index))
            ):
                raise DataError("Use the same unique, held-out probe IDs on every call")
            values = pd.to_numeric(pred, errors="coerce").astype(float)
            if not np.isfinite(values).all():
                raise DataError("Return finite numeric predictions")
            runs[label] = values.set_axis(keys)
        frame = pd.DataFrame(runs)
        frame["max_abs_change"] = frame.sub(frame.original, axis=0).abs().max(axis=1)
        return frame

    @classmethod
    def load(cls, path: str | Path) -> InnerFolds:
        """Restore a saved partition without regenerating it from a seed."""
        df = pd.read_csv(path, dtype=str, keep_default_na=False, skip_blank_lines=False)
        if list(df.columns) != ["sample", "fold"]:
            raise DataError("Expected sample and fold columns")
        n = df.fold.nunique()
        if set(df.fold) != {str(i) for i in range(1, n + 1)}:
            raise DataError("Fold numbers must be consecutive starting at 1")
        return cls(tuple(tuple(df.loc[df.fold == str(i), "sample"]) for i in range(1, n + 1)))


def inner_folds(samples: Iterable[object], *, n_splits: int = 5, seed: int = 42) -> InnerFolds:
    """Shuffle sorted training IDs and balance donor counts, without looking at ages."""
    ids = sorted(set(_ids(samples)))
    if not isinstance(n_splits, int) or not 2 <= n_splits <= len(ids):
        raise DataError("Use between 2 and the number of training samples for n_splits")
    np.random.default_rng(seed).shuffle(ids)
    return InnerFolds(tuple(tuple(ids[i::n_splits]) for i in range(n_splits)))
