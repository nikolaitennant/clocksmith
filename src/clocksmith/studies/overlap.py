"""Check whether comparable ages occur across sample groups before fitting."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from decimal import Decimal

import numpy as np
import pandas as pd

from ..data.quality import check_subject_samples, checked_ids
from ..errors import DataError
from .study import prediction_field


def age_bands(cuts: object) -> pd.IntervalIndex:
    """Use identical observed-age intervals for overlap and error summaries."""
    if not isinstance(cuts, Iterable) or isinstance(cuts, str | bytes):
        raise DataError("Supply a sequence of age cut points")
    points = list(cuts)
    if any(
        isinstance(x, bool) or not isinstance(x, int | float | np.integer | np.floating)
        for x in points
    ):
        raise DataError("Use numeric age cut points")
    edges = np.array(points, dtype=float)
    if not np.isfinite(edges).all() or (edges[1:] <= edges[:-1]).any():
        raise DataError("Use strictly increasing finite age cut points")
    return pd.IntervalIndex.from_breaks([-np.inf, *edges, np.inf], closed="left")


def _numeric_ages(raw: pd.Series) -> pd.Series:
    # Validate mixed columns before grouping. True and 1 compare equal.
    message = "Age overlap requires finite numeric ages"
    if raw.dtype.kind not in "iuf" and any(
        isinstance(x, bool) or not isinstance(x, str | int | float | np.integer | np.floating)
        for x in raw
    ):
        raise DataError(message)
    try:
        ages = raw.astype(float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DataError(message) from exc
    if not np.isfinite(ages).all():
        raise DataError(message)
    return ages


def _samples(metadata: pd.DataFrame, age: str, sample: str, by: str) -> pd.DataFrame:
    fields = (age, sample, by)
    if not isinstance(metadata, pd.DataFrame) or metadata.empty or not metadata.columns.is_unique:
        raise DataError("Provide nonempty sample metadata with unique columns")
    for name in fields:
        if not isinstance(name, str) or not name.strip() or name not in metadata:
            raise DataError(f"Missing metadata column {name!r}")
        if prediction_field(name):
            raise DataError("Use observed metadata to check age overlap")
    if len(set(fields)) != len(fields):
        raise DataError("Use separate columns for age, sample and group")
    ids = checked_ids(metadata[sample])
    check_subject_samples(metadata, sample)
    groups = checked_ids(metadata[by], "group labels")
    values = pd.DataFrame({"age": _numeric_ages(metadata[age]), "group": groups})
    samples = values.groupby(ids, observed=True)
    if samples.nunique().gt(1).any().any():
        raise DataError("Each sample needs one age and one group")
    units = samples.first().reset_index(drop=True)
    if units.group.nunique() < 2:
        raise DataError("Age overlap needs at least two observed groups")
    return units.sort_values("age", ignore_index=True)


def _covered(units: pd.DataFrame, gap: Decimal) -> list[bool]:
    # Slide a closed window over sorted ages. Each sample supplies its own
    # group, so a complete window contains a peer from every other group.
    ages = [Decimal(str(x)) for x in units.age]
    labels = units.group.tolist()
    required = len(set(labels))
    counts: Counter[str] = Counter()
    left = right = 0
    covered = []
    for age in ages:
        while right < len(ages) and ages[right] - age <= gap:
            counts[labels[right]] += 1
            right += 1
        while age - ages[left] > gap:
            counts[labels[left]] -= 1
            if not counts[labels[left]]:
                del counts[labels[left]]
            left += 1
        covered.append(len(counts) == required)
    return covered


def age_overlap(
    metadata: pd.DataFrame,
    *,
    age: str,
    sample: str,
    by: str,
    max_gap: float = 0,
    cuts: Sequence[float] = (),
) -> pd.DataFrame:
    """Count samples with a nearby age in every other group.

    Pass a sample table or cell annotations such as ``cells.obs``. Each
    sample must have one numeric age and one group label. Repeated rows
    count once. A peer may be reused and may lie in a different age band.
    The maximum age difference is inclusive, in the same units as age.
    The default requires equal ages.

    Return one row per observed group and requested age band, including
    empty bands. ``with_peers`` counts samples that meet the rule and
    ``fraction`` divides that count by ``samples`` (undefined for zero).
    Each cut starts a new band. The check describes overlap only. It
    neither pairs samples nor adjusts predictions.
    """
    if (
        isinstance(max_gap, bool)
        or not isinstance(max_gap, int | float | np.integer | np.floating)
        or not np.isfinite(max_gap)
        or max_gap < 0
    ):
        raise DataError("Use a finite non-negative max_gap in age units")
    bands = age_bands(cuts)
    units = _samples(metadata, age, sample, by)
    units["covered"] = _covered(units, Decimal(str(float(max_gap))))
    units["age_band"] = pd.cut(units.age, bands)
    result = units.groupby(["group", "age_band"], observed=False).agg(
        samples=("age", "size"),
        min_age=("age", "min"),
        max_age=("age", "max"),
        with_peers=("covered", "sum"),
    )
    result["fraction"] = result.with_peers / result.samples
    return result.reset_index()
