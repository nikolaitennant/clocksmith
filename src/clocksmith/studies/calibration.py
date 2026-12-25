"""Compare calibrations on held-out groups and estimate sample-level intervals."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ..accelerate import calibrate
from ..data.quality import checked_ids
from ..errors import DataError

_METHODS = {"native": "reading", "linear": "linear", "bounded": "calibrated"}


def _age_bands(cuts: object) -> pd.IntervalIndex:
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


def grouped_errors(
    units: pd.DataFrame,
    predictions: pd.DataFrame,
    sample: str,
    cuts: Sequence[float],
    groups: Sequence[str],
    compare_shared: bool,
) -> pd.DataFrame:
    """Group the per-sample readings without reweighting samples by cell count."""
    if units.empty or "error" not in units:
        raise DataError("Age errors require numeric observations and estimates")
    values = units.assign(observed=pd.to_numeric(units.observed))
    values.index.name = None
    numeric = values[["observed", "estimate", "error"]].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(numeric).all():
        raise DataError("Age errors require finite ages and estimates")
    # Temporary keys keep annotations such as "estimate" separate from the readings.
    keys = [f"_group_{i}" for i in range(len(groups))]
    for key, column in zip(keys, groups, strict=True):
        if column not in predictions:
            raise DataError(f"Grouping column {column!r} is missing")
        group = checked_ids(predictions[column], "group labels")
        labels = group.groupby(predictions[sample].astype(str))
        if labels.nunique().ne(1).any():
            raise DataError(f"Each sample needs one {column!r} value")
        values[key] = labels.first()
    metrics = {
        "samples": ("estimate", "size"),
        "mean_age": ("observed", "mean"),
        "mean_prediction": ("estimate", "mean"),
        "mean_error": ("error", "mean"),
        "mae": ("mae", "mean"),
    }
    if compare_shared:
        # Use one estimate per sample. Observed age bands must never set the reference.
        estimates = values.estimate.astype(float)
        values["shared"] = (
            estimates.groupby([values[key] for key in keys], observed=True).transform("mean")
            if keys
            else estimates.mean()
        )
        values["shared_error"] = (values.shared - values.observed).abs()
        metrics["shared_prediction"] = ("shared", "first")
        metrics["shared_mae"] = ("shared_error", "mean")
    names = ["group"] if len(groups) == 1 else list(groups)
    reserved = {"age_band", *metrics}
    if compare_shared:
        reserved.add("mae_saved")
    for name in names:
        if name in reserved:
            raise DataError(f"Rename grouping column {name!r} to avoid an age report field")
    values["age_band"] = pd.cut(values.observed, _age_bands(cuts))
    result = values.groupby([*keys, "age_band"], observed=True, as_index=False).agg(**metrics)
    if compare_shared:
        result["mae_saved"] = result.shared_mae - result.mae
    return result.rename(columns=dict(zip(keys, names, strict=True)))


def _fit_controls(train: pd.DataFrame, held: pd.DataFrame) -> pd.DataFrame:
    """Leave all samples from the held group out of both inverse maps."""
    result = held.copy()
    result["linear"] = np.nan
    result["calibrated"] = np.nan
    if train.observed.nunique() >= 2 and train.reading.nunique() >= 2:
        line = stats.linregress(train.reading, train.observed)
        result["linear"] = line.intercept + line.slope * held.reading
    try:
        curve = calibrate(
            train,
            np.ones(len(train), dtype=bool),
            age="observed",
            value="reading",
            sample="sample",
        )
    except DataError as exc:
        result["status"] = str(exc)
    else:
        result["calibrated"] = curve.apply(held.reading.to_numpy(dtype=float))
        result["status"] = np.where(
            np.isfinite(result.calibrated), "supported", "outside reference range"
        )
    result["absolute_error"] = (result.calibrated - result.observed).abs()
    return result


def review_controls(ref: pd.DataFrame, age: str, sample: str, value: str, key: str) -> pd.DataFrame:
    """Reduce cells once, then refit the two calibrations for each held group."""
    reference = pd.DataFrame(
        {
            "sample": ref[sample].astype(str),
            "held_group": ref[key],
            "observed": pd.to_numeric(ref[age], errors="coerce").astype(float),
            "reading": pd.to_numeric(ref[value], errors="coerce").astype(float),
        }
    )
    if not np.isfinite(reference[["observed", "reading"]].to_numpy()).all():
        raise DataError("Calibration needs finite numeric control ages and readings")
    samples = reference.groupby("sample", observed=True, sort=False)
    if samples["observed"].nunique().gt(1).any() or samples.held_group.nunique().gt(1).any():
        raise DataError("Each control sample needs one age and one calibration group")
    units = samples.agg(
        held_group=("held_group", "first"),
        observed=("observed", "first"),
        reading=("reading", "mean"),
    ).reset_index()
    return pd.concat(
        [
            _fit_controls(units.loc[units.held_group.ne(key)], held)
            for key, held in units.groupby("held_group", observed=True, sort=False)
        ],
        ignore_index=True,
    )


def calibration_tables(review: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Count even wholly unsupported groups and compare methods on identical rows."""
    common = review[list(_METHODS.values())].notna().all(axis=1)
    summary = []
    groups = []
    for method, column in _METHODS.items():
        error = (review[column] - review.observed).abs()
        data = pd.DataFrame(
            {"held_group": review.held_group, "error": error, "matched": error.where(common)}
        )
        per_group = (
            data.groupby("held_group", observed=True, sort=False)
            .agg(
                eligible=("error", "size"),
                retained=("error", "count"),
                mae=("error", "mean"),
                matched=("matched", "count"),
                matched_mae=("matched", "mean"),
            )
            .reset_index()
        )
        per_group["coverage"] = per_group.retained / per_group.eligible
        groups.append(per_group.assign(method=method))
        summary.append(
            {
                "method": method,
                "eligible": len(review),
                "retained": int(error.count()),
                "coverage": error.notna().mean(),
                "groups": len(per_group),
                "missing_groups": int(per_group.retained.eq(0).sum()),
                "partial_groups": int(per_group.coverage.between(0, 1, inclusive="neither").sum()),
                "sample_mae": error.mean(),
                "group_mae": per_group.mae.mean(),
                "matched": int(common.sum()),
                "matched_group_mae": per_group.matched_mae.mean(),
            }
        )
    return {
        "calibration_summary": pd.DataFrame(summary),
        "calibration_groups": pd.concat(groups, ignore_index=True),
    }


def age_order(review: pd.DataFrame, ref: pd.DataFrame, sample: str, by: str | None) -> pd.DataFrame:
    """Check age ordering on native sample means separately for each observed subgroup."""
    levels = pd.Series("all", index=review.index)
    if by:
        labels = ref[by].astype(str).groupby(ref[sample].astype(str), observed=True)
        if labels.nunique().ne(1).any():
            raise DataError(f"One {by} value is required per control sample")
        levels = review["sample"].map(labels.first())
    rows = []
    for level, data in review.groupby(levels, sort=False, observed=True):
        means = data.groupby("observed", sort=True).reading.mean()
        state = (
            "insufficient ages"
            if len(means) < 2
            else ("increasing" if means.diff().iloc[1:].gt(0).all() else "not increasing")
        )
        rows.append(
            {
                "field": by or "all",
                "level": level,
                "samples": len(data),
                "ages": len(means),
                "age_means": ", ".join(f"{a:g} → {v:.4g}" for a, v in means.items()),
                "order": state,
            }
        )
    return pd.DataFrame(rows)


def conformal_intervals(
    table: pd.DataFrame,
    age: str,
    sample: str,
    value: str,
    mask: pd.Series | np.ndarray,
    coverage: float,
) -> pd.DataFrame:
    """Use a finite-sample order statistic of independent absolute sample errors."""
    from decimal import ROUND_CEILING, Decimal

    if not 0 < coverage < 1:
        raise DataError("Choose coverage strictly between zero and one")
    if isinstance(mask, pd.Series) and not mask.index.equals(table.index):
        raise DataError("Align the calibration index to the predictions")
    if (
        not pd.api.types.is_bool_dtype(mask)
        or np.shape(mask) != (len(table),)
        or np.any(pd.isna(mask))
        or not np.any(mask)
        or np.all(mask)
    ):
        raise DataError("Select calibration and query samples with an aligned boolean mask")
    if age not in table or value not in table or table[sample].astype(str).str.strip().eq("").any():
        raise DataError("Supply numeric calibration ages, readings and sample IDs")
    for key in ("fold", "clocksmith_fold"):
        if key in table and len(table[key].unique()) > 1:
            raise DataError("Use a fixed clock, not predictions from multiple folds")
    frame = pd.DataFrame(
        {
            "id": table[sample].astype(str),
            "age": pd.to_numeric(table[age], errors="coerce").astype(float),
            "value": pd.to_numeric(table[value], errors="coerce").astype(float),
            "calibration": np.asarray(mask, dtype=bool),
        }
    )
    if (
        not np.isfinite(frame.value).all()
        or not np.isfinite(frame.loc[frame.calibration, "age"]).all()
    ):
        raise DataError("Use finite readings and numeric ages for every calibration sample")
    groups = frame.groupby("id", sort=False, observed=True)
    if groups.calibration.nunique().gt(1).any() or groups.age.nunique().gt(1).any():
        raise DataError("Each sample needs a single age and cannot cross the calibration split")
    units = groups.agg(
        age=("age", "first"), estimate=("value", "mean"), reference=("calibration", "first")
    )
    ref = units.loc[units.reference]
    n = len(ref)
    rank = int((Decimal(str(coverage)) * (n + 1)).to_integral_value(rounding=ROUND_CEILING))
    if rank > n:
        raise DataError(
            f"Only {n} calibration samples. Need more for a finite interval "
            f"at {coverage:.1%} coverage."
        )
    radius = np.sort((ref.age - ref.estimate).abs().to_numpy())[rank - 1]
    query = units.loc[~units.reference, ["estimate"]].reset_index().rename(columns={"id": "sample"})
    return query.assign(
        lower=query.estimate - radius,
        upper=query.estimate + radius,
        coverage=coverage,
        n_calibration=n,
    )
