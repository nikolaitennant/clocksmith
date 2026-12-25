"""Comparing predicted age between groups of cells.

A clock applied to a new experiment gives every cell a predicted age. Whether
a mutant, a diet or a disease model looks older is then a comparison between
groups of cells of the same chronological age from the same experiment::

    table = clocksmith.predict(run_dir, cells, missing_genes="zero")
    clocksmith.acceleration(
        table, by="genotype", reference="control", within=["age", "sex"], sample="sample"
    )

The comparison is always against a reference group measured alongside the
others. Predicted ages on a new dataset are shifted by whatever differs
between it and the training data, so only differences within the dataset
mean anything.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
from scipy import stats

from .data.quality import checked_ids
from .errors import DataError
from .utils.sorting import natural_key

logger = logging.getLogger(__name__)

ALL = "all"
PUBLIC = ("n_cells", "n_samples", "reference_mean", "mean", "difference", "ci_low", "ci_high")


def _value_column(predictions: pd.DataFrame, value: str | None) -> str:
    if value is not None:
        return value
    expected = [column for column in predictions.columns if column.startswith("expected_")]
    if len(expected) == 1:
        return expected[0]
    has_number = "predicted" in predictions.columns and pd.api.types.is_numeric_dtype(
        predictions["predicted"]
    )
    if not expected and has_number:
        return "predicted"
    found = ", ".join(expected) if expected else "no expected_* column and no numeric 'predicted'"
    raise DataError(f"Name the column holding the predicted value with `value` (found: {found})")


def _require_values(table: pd.DataFrame, columns: Sequence[str]) -> None:
    """Check identifiers before string conversion or grouping can hide missing data."""
    missing = [name for name in columns if name not in table.columns]
    if missing:
        raise DataError(f"Columns {missing} are not in the predictions table")
    for name in columns:
        count = int(table[name].isna().sum())
        if count:
            raise DataError(
                f"Missing '{name}' in {count} row(s). "
                "Fill in missing values or remove those rows before comparing groups."
            )


def _numbers(table: pd.DataFrame, column: str) -> np.ndarray:
    values = pd.to_numeric(table[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise DataError(f"Column '{column}' must contain finite numbers for every selected cell")
    return values


def _standard_error(group: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    """Welch's standard error of a difference in means, and its degrees of freedom."""
    if min(len(group), len(reference)) < 2:
        return np.nan, np.nan
    parts = np.array([group.var(ddof=1) / len(group), reference.var(ddof=1) / len(reference)])
    total = parts.sum()
    if total == 0:
        return 0.0, float(len(group) + len(reference) - 2)
    freedom = total**2 / (parts**2 / np.array([len(group) - 1, len(reference) - 1])).sum()
    return float(np.sqrt(total)), float(freedom)


def _bounds(difference: float, error: float, freedom: float) -> tuple[float, float]:
    if np.isnan(error):
        return np.nan, np.nan
    half_width = float(stats.t.ppf(0.975, freedom)) * error if error > 0 else 0.0
    return difference - half_width, difference + half_width


@dataclass(frozen=True)
class Calibration:
    """How a clock's readings map onto real days, measured on known-age cells.

    The map is the curve through the reference group's ages, not a single
    slope: a clock's response to age is often bent as well as squashed, and
    dividing by one slope then overcorrects at one end. A reading is turned
    back into days by finding where it falls on that curve.

    Attributes
    ----------
    ages, readings
        The reference ages and what the clock read at each, which is the
        curve. Readings must rise with age for any of this to mean anything.
    range
        The lowest and highest reading any reference sample gave. Readings
        outside it cannot be turned into days.
    slope, r
        A straight line through the same points, for description only: a slope
        below 1 says the clock compresses the range, and ``r`` near 1 that it
        orders the ages well. ``r`` well below 1 means the clock is not
        reading age in this dataset and the corrected values are not worth
        having.
    n_points
        How many samples the curve was measured on.
    """

    ages: tuple[float, ...]
    readings: tuple[float, ...]
    range: tuple[float, float]
    slope: float
    r: float
    n_points: int

    def apply(self, readings: np.ndarray) -> np.ndarray:
        """Turn clock readings into real days, as ``nan`` beyond the reference.

        Between the reference ages a reading is read off the curve. Past the
        outermost age it is carried on along the last segment, but only as far
        as the reference samples themselves reached: those samples scatter
        around their age's mean, so half of those at the oldest age read above
        it, and refusing them would throw away the reference group's own data.
        Beyond that spread there is nothing to say how much older a reading
        means, so it is not guessed at.
        """
        values = np.asarray(readings, dtype=float)
        low, high = self.range
        days = np.interp(values, self.readings, self.ages)
        edges = (
            (values < self.readings[0], 0, 1),
            (values > self.readings[-1], -1, -2),
        )
        for beyond, inner, outer in edges:
            # Taking the end segment from the inner point outwards makes rise
            # and run both negative at the young end and both positive at the
            # old end, so one expression carries on either end alike.
            rise = self.readings[inner] - self.readings[outer]
            run = self.ages[inner] - self.ages[outer]
            if rise != 0:
                days = np.where(
                    beyond,
                    self.ages[inner] + (values - self.readings[inner]) * run / rise,
                    days,
                )
        return np.where((values < low) | (values > high), np.nan, days)


def calibrate(
    predictions: pd.DataFrame,
    reference: pd.Series | np.ndarray,
    *,
    age: str = "age",
    value: str | None = None,
    sample: str | None = None,
) -> Calibration:
    """Measure what a clock reads at known ages, to convert its readings to days.

    A clock can give a narrower range of scores in a second experiment.
    For example, simulated control samples aged 10, 20 and 30 days might
    receive scores of 8, 13 and 18. A five-unit change then spans ten days
    on this reference curve. A shift on the curve alone cannot establish
    a change in lifespan or the rate of aging.

    Use controls measured alongside the groups being compared. Verify
    that their mean scores increase with known age before calibrating.

    The curve is measured on sample means and must be applied to sample means:
    pass it to :func:`acceleration`, which averages each sample before
    converting. Single cells scatter far wider than their sample's mean, so
    converting cell by cell would put most of them outside the curve.

    Readings outside the reference group's own range convert to ``nan`` rather
    than being extrapolated, so a group reading past the oldest reference is
    reported as unconvertible instead of given a number the data cannot
    support. Reference samples at an age above the groups being measured avoid
    that.

    This is only valid where the reference ages are known and the group being
    measured is what is in question, as with a disease model against controls
    of several ages. Comparing one sex with another has no such reference, and
    calibrating there would be circular.

    Examples
    --------
    >>> table = clocksmith.predict(run, experiment)  # doctest: +SKIP
    >>> fit = calibrate(  # doctest: +SKIP
    ...     table, table["condition"] == "control", sample="library"
    ... )
    >>> clocksmith.acceleration(  # doctest: +SKIP
    ...     table,
    ...     by="condition",
    ...     reference="control",
    ...     within=["age"],
    ...     sample="library",
    ...     calibration=fit,
    ... )

    Parameters
    ----------
    predictions
        One row per cell, as returned by :func:`clocksmith.predict`.
    reference
        Which rows measure the curve: a boolean mask over ``predictions``,
        usually ``predictions[column] == "control"``.
    age
        Column holding each cell's true age, needed for the reference rows.
    value
        Column holding the reading. Defaults to the table's only ``expected_*``
        column, or ``predicted`` for a regression model.
    sample
        Column naming the animal or library each cell came from. The curve is
        measured on sample means, so a large sample cannot pull it. Without it
        every cell counts and large samples dominate.

    Returns
    -------
    Calibration
        The curve, to hand to :func:`acceleration`.
    """
    units = _reference_means(predictions, reference, age, value, sample)
    curve = units.groupby("age", sort=True)["reading"].mean()
    if len(curve) < 2:
        raise DataError(
            f"Calibration needs reference cells of at least two ages; "
            f"'{age}' has only {curve.index[0]:g}"
        )
    if not curve.is_monotonic_increasing or not curve.is_unique:
        readings = ", ".join(f"{a:g} days reads {r:.2f}" for a, r in curve.items())
        raise DataError(
            f"The reference cells do not read older with age ({readings}), so this clock "
            "is not reading age in this dataset and cannot be calibrated"
        )
    line = stats.linregress(units["age"], units["reading"])
    fit = Calibration(
        ages=tuple(float(value) for value in curve.index),
        readings=tuple(float(value) for value in curve.to_numpy()),
        range=(float(units["reading"].min()), float(units["reading"].max())),
        slope=float(line.slope),
        r=float(line.rvalue),
        n_points=len(units),
    )
    logger.info(
        "Calibrated on %d samples at ages %s: the clock reads %.2f days per real day (r %.3f)",
        fit.n_points,
        ", ".join(f"{value:g}" for value in fit.ages),
        fit.slope,
        fit.r,
    )
    return fit


def _reference_means(
    predictions: pd.DataFrame,
    reference: pd.Series | np.ndarray,
    age: str,
    value: str | None,
    sample: str | None,
) -> pd.DataFrame:
    """Give one observation to each reference sample, regardless of cell count."""
    if isinstance(reference, pd.Series) and not reference.index.equals(predictions.index):
        raise DataError("The reference mask must have the same row index as the predictions")
    if not pd.api.types.is_bool_dtype(reference) or np.asarray(pd.isna(reference)).any():
        raise DataError("Select reference cells with a boolean mask without missing values")
    mask = np.asarray(reference, dtype=bool)
    if mask.shape != (len(predictions),):
        raise DataError(
            f"reference must be a mask over all {len(predictions)} rows, got {mask.shape}"
        )
    if not mask.any():
        raise DataError("The reference selects no cells, so there is nothing to calibrate on")
    column = _value_column(predictions, value)
    selected = predictions.loc[mask]
    _require_values(selected, [age, column, *([sample] if sample else [])])
    known = pd.DataFrame({"age": _numbers(selected, age), "reading": _numbers(selected, column)})
    if sample is None:
        logger.warning(
            "No sample column given: the curve is measured on cells, so a large library "
            "pulls it towards its own age."
        )
        return known
    units = known.groupby(checked_ids(selected[sample]).to_numpy(), sort=True)
    if (units["age"].min() != units["age"].max()).any():
        raise DataError(
            f"Some '{sample}' values span multiple ages. Give each reference sample a unique ID."
        )
    return units.agg(age=("age", "first"), reading=("reading", "mean"))


def acceleration(
    predictions: pd.DataFrame,
    by: str,
    reference: str,
    *,
    within: Sequence[str] = (),
    sample: str | None = None,
    value: str | None = None,
    calibration: Calibration | None = None,
) -> pd.DataFrame:
    """Compare predicted age between groups, relative to a reference group.

    Parameters
    ----------
    predictions
        One row per cell, as returned by :func:`clocksmith.predict`.
    by
        Column naming each cell's group, e.g. ``"genotype"``.
    reference
        The value of ``by`` to compare the other groups against.
    within
        Columns to match on. The comparison is made separately for every
        combination of their values (each chronological age and sex, say), so
        a group is only ever compared with reference cells of the same kind.
    sample
        Column naming the biological sample (animal, library) each cell came
        from. Cells from one sample are not independent, so when this is given
        the unit of analysis is the sample's mean and intervals reflect
        variation between samples. Without it every cell is a unit, and the
        intervals are too narrow to support a claim.
    value
        Column holding the predicted value. Defaults to the table's only
        ``expected_*`` column, or ``predicted`` for a regression model.
    calibration
        A curve from :func:`calibrate`, turning the clock's readings into real
        days. It is applied to each sample's mean, which is what it was
        measured on. A sample reading outside the reference group's range has
        no age on that curve and is dropped, with a warning naming how many;
        the differences are then in days.

    Returns
    -------
    pandas.DataFrame
        One row per stratum and group, then one row per group pooling the
        strata (``"all"`` in the ``within`` columns) only for disjoint samples.
        ``difference`` is the group's mean minus the reference's. Positive means the group looks
        older. ``ci_low`` and ``ci_high`` are a 95% interval from Welch's
        t-test on the units, and are missing when either side has a single
        unit. With two or three samples a side they are wide, as they should be.
    """
    within = list(within)
    cells = _comparison_cells(predictions, by, reference, within, sample, value)
    if calibration is not None:
        cells = _calibrated_cells(cells, calibration)

    rows: list[dict[str, object]] = []
    # pandas types a group key as a scalar, so the tuple is named explicitly.
    strata: dict[tuple[str, ...], pd.DataFrame] = {
        cast("tuple[str, ...]", key): members
        for key, members in cells.groupby("stratum", sort=False)
    }
    for stratum in sorted(strata, key=lambda values: [natural_key(value) for value in values]):
        labels = dict(zip(within, stratum, strict=True)) if within else {}
        rows.extend(_compare_stratum(strata[stratum], reference, labels))
    if not rows:
        raise DataError(
            "No group can be compared with the reference. Check the matching columns "
            "and, if calibrating, the range covered by the reference samples."
        )
    if within:
        # Welch pooling assumes independent strata, including the reference arm.
        if cells.groupby("unit")["stratum"].nunique().gt(1).any():
            logger.warning("Samples occur in multiple strata. Reporting stratum estimates only.")
        else:
            rows.extend(_pool_strata(rows, within))
    table = pd.DataFrame(rows).rename(columns={"group": by})
    if sample is None:
        table["n_samples"] = np.nan
    order = [*within, by]
    return table[[*order, *[c for c in PUBLIC if c not in order]]].reset_index(drop=True)


def _comparison_cells(
    predictions: pd.DataFrame,
    by: str,
    reference: str,
    within: list[str],
    sample: str | None,
    value: str | None,
) -> pd.DataFrame:
    """Keep group and sample identifiers separate from the columns used for matching."""
    needed = [by, *within, *([sample] if sample else [])]
    column = _value_column(predictions, value)
    _require_values(predictions, [*needed, column])
    groups = predictions[by].astype(str)
    if reference not in set(groups):
        raise DataError(
            f"'{reference}' is not a value of '{by}'. Values: {', '.join(sorted(set(groups)))}"
        )
    if sample is None:
        logger.warning(
            "No sample column given: every cell counts as a unit. Cells from one animal "
            "or library are not independent, so these intervals are too narrow."
        )

    cells = pd.DataFrame(
        {
            "group": groups.to_numpy(),
            "value": _numbers(predictions, column),
            "unit": checked_ids(predictions[sample]).to_numpy()
            if sample
            else np.arange(len(groups)),
        }
    )
    if sample and cells.groupby("unit")["group"].nunique().gt(1).any():
        raise DataError("Sample IDs span treatments. This comparison requires independent arms.")
    # The stratum is kept as the tuple of its values, never as those values
    # joined into one string: a value holding the separator would otherwise be
    # split back into the wrong number of parts.
    if within:
        cells["stratum"] = list(
            zip(*(predictions[column].astype(str) for column in within), strict=True)
        )
    else:
        cells["stratum"] = [(ALL,)] * len(cells)
    return cells


def _calibrated_cells(cells: pd.DataFrame, calibration: Calibration) -> pd.DataFrame:
    """Apply the calibration to sample means, retaining the original cell counts."""
    means = cells.groupby(["stratum", "group", "unit"], sort=False)["value"].transform("mean")
    cells["value"] = calibration.apply(means.to_numpy())
    lost = cells.loc[cells["value"].isna(), "unit"].nunique()
    if lost:
        logger.warning(
            "%d samples read outside the reference group's range (%.2f to %.2f) and have "
            "no age on its curve; they are left out. Measure reference samples at a wider "
            "spread of ages to cover them.",
            lost,
            *calibration.range,
        )
    return cells.dropna(subset=["value"])


def _compare_stratum(
    members: pd.DataFrame, reference: str, labels: dict[str, str]
) -> list[dict[str, object]]:
    """One row per non-reference group among cells that share a stratum."""
    units = members.groupby(["group", "unit"], sort=True)["value"].mean()
    if reference not in units.index.get_level_values("group"):
        logger.warning("No '%s' cells in %s; left out", reference, labels or "the data")
        return []
    baseline = units[reference].to_numpy()
    rows: list[dict[str, object]] = []
    for group in sorted(set(members["group"]) - {reference}):
        values = units[group].to_numpy()
        difference = float(values.mean() - baseline.mean())
        error, freedom = _standard_error(values, baseline)
        low, high = _bounds(difference, error, freedom)
        rows.append(
            {
                **labels,
                "group": group,
                "n_cells": int((members["group"] == group).sum()),
                "n_samples": len(values),
                "reference_mean": float(baseline.mean()),
                "mean": float(values.mean()),
                "difference": difference,
                "ci_low": low,
                "ci_high": high,
                "_error": error,
                "_freedom": freedom,
            }
        )
    return rows


def _pool_strata(rows: list[dict[str, object]], within: list[str]) -> list[dict[str, object]]:
    """One row per group: its strata averaged, weighted by their number of units."""
    pooled: list[dict[str, object]] = []
    strata = pd.DataFrame(rows)
    for group, part in strata.groupby("group", sort=True) if rows else ():
        weights = (part["n_samples"] / part["n_samples"].sum()).to_numpy(dtype=float)
        centre = float(part["difference"].to_numpy(dtype=float) @ weights)
        # Strata are independent: variances add, and Satterthwaite's formula
        # gives the degrees of freedom of the weighted sum.
        variances = (weights * part["_error"].to_numpy(dtype=float)) ** 2
        error = float(np.sqrt(variances.sum()))
        with np.errstate(divide="ignore", invalid="ignore"):
            freedom = variances.sum() ** 2 / (variances**2 / part["_freedom"].to_numpy()).sum()
        low, high = _bounds(centre, error, float(freedom) if error > 0 else 1.0)
        pooled.append(
            {
                **dict.fromkeys(within, ALL),
                "group": group,
                "n_cells": int(part["n_cells"].sum()),
                "n_samples": int(part["n_samples"].sum()),
                "reference_mean": np.nan,
                "mean": np.nan,
                "difference": centre,
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pooled
