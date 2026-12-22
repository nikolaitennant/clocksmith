"""Sample-level calibration, contrasts and composition sensitivity."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..accelerate import acceleration, calibrate
from ..errors import DataError
from ..genes import gene_overlap


def _strata(
    table: pd.DataFrame, within: Sequence[str]
) -> Iterator[tuple[dict[str, str], pd.DataFrame]]:
    if not within:
        yield {}, table
        return
    groups = table.groupby(list(within), observed=True, sort=False)
    for keys, rows in groups:
        values = keys if isinstance(keys, tuple) else (keys,)
        yield dict(zip(within, map(str, values), strict=True)), rows


def _require(table: pd.DataFrame, fields: Sequence[str]) -> None:
    for field in fields:
        if (
            field not in table
            or table[field].isna().any()
            or table[field].astype(str).str.strip().eq("").any()
        ):
            raise DataError(f"Missing or incomplete annotation {field}")


def matched(
    table: pd.DataFrame, by: str, reference: str, sample: str, value: str, within: Sequence[str]
) -> pd.DataFrame:
    """Keep unmatched strata visible and never pool repeated animals across cell types."""
    _require(table, [by, sample, value, *within])
    labels = table[by].astype(str)
    arms = sorted(set(labels) - {str(reference)})
    if not arms or reference not in set(labels):
        raise DataError("Need a reference and at least one comparison group")
    if labels.groupby(table[sample], observed=True).nunique().gt(1).any():
        raise DataError("Sample IDs span treatments. This comparison requires independent arms.")
    rows: list[dict[Any, Any]] = []
    for keys, group in _strata(table, within):
        membership = group[by].astype(str)
        for arm in arms:
            n = group.loc[membership.eq(arm), sample].nunique()
            n_ref = group.loc[membership.eq(reference), sample].nunique()
            record = {**keys, by: arm, "n_samples": n, "reference_samples": n_ref}
            if not min(n, n_ref):
                rows.append({**record, "status": "unmatched", "difference": np.nan})
                continue
            part = group.loc[membership.isin([arm, reference])]
            row = acceleration(part, by, reference, sample=sample, value=value).iloc[0].to_dict()
            status = "descriptive" if min(n, n_ref) < 2 else "matched"
            rows.append({**record, **row, "status": status})
    return pd.DataFrame(rows)


def _fixed(
    table: pd.DataFrame, by: str, reference: str, sample: str, value: str, cell_type: str
) -> dict[str, Any]:
    labels = table[by].astype(str)
    types = table[cell_type].astype(str)
    subjects = table[sample].astype(str)
    # Requiring support in every subject prevents subject composition changing by type.
    frequencies = pd.crosstab(subjects, types, normalize="index")
    shared = frequencies.columns[frequencies.gt(0).all()]
    ref_ids = subjects[labels.eq(reference)].unique()
    if not len(shared) or not len(ref_ids) or labels.nunique() < 2:
        return {"coverage": 0.0, "difference": np.nan, "status": "unmatched"}
    weights = frequencies.loc[ref_ids, shared].mean()
    mass = float(weights.sum())
    means = table.pivot_table(
        index=subjects, columns=types, values=value, aggfunc="mean", observed=True
    )
    reading = means[shared] @ (weights / mass)
    summary = pd.DataFrame({"arm": labels.groupby(subjects).first(), "score": reading})
    summary["subject"] = summary.index
    result = matched(summary, "arm", reference, "subject", "score", ()).iloc[0].to_dict()
    result.pop("arm")
    fields = {str(k): v for k, v in result.items()}
    return {
        **fields,
        "coverage": mass,
        "min_coverage": float(frequencies[shared].sum(axis=1).min()),
        "supported_types": ", ".join(map(str, shared)),
    }


def composition(
    table: pd.DataFrame,
    by: str,
    reference: str,
    sample: str,
    value: str,
    within: Sequence[str],
    cell_type: str,
) -> pd.DataFrame:
    """Standardize both arms to mean reference fractions on shared support."""
    _require(table, [cell_type])
    if cell_type in within:
        raise DataError("Specify the cell type separately from the matching variables")
    whole = matched(table, by, reference, sample, value, within).assign(analysis="observed")
    individual = matched(table, by, reference, sample, value, [*within, cell_type]).assign(
        analysis="within_type"
    )
    fixed = []
    for keys, group in _strata(table, within):
        for arm in whole[by].unique():
            part = group[group[by].astype(str).isin([reference, arm])]
            record = (
                _fixed(part, by, reference, sample, value, cell_type)
                if len(part)
                else {"coverage": 0.0, "status": "unmatched"}
            )
            fixed.append({**keys, by: arm, "analysis": "standardized", **record})
    return pd.DataFrame([*whole.to_dict("records"), *individual.to_dict("records"), *fixed])


def calibration_review(
    table: pd.DataFrame,
    age: str,
    sample: str,
    value: str,
    reference: pd.Series | np.ndarray,
    group: str | None,
) -> pd.DataFrame:
    """Keep one animal or collection group out of the curve for each control score."""
    key = group or sample
    _require(table, [age, sample, value, key])
    if isinstance(reference, pd.Series) and not reference.index.equals(table.index):
        raise DataError("Reference index differs from the predictions")
    if (
        not pd.api.types.is_bool_dtype(reference)
        or np.shape(reference) != (len(table),)
        or np.any(pd.isna(reference))
        or not np.any(reference)
    ):
        raise DataError("Use an aligned, nonempty, complete boolean reference mask")
    ref = table.loc[np.asarray(reference, dtype=bool)].copy()
    summary = ref.groupby(sample, observed=True)
    if summary[age].nunique().gt(1).any() or summary[key].nunique().gt(1).any():
        raise DataError("Each control sample needs one age and one calibration group")
    rows = []
    for label, held in ref.groupby(key, observed=True):
        fit = None
        reason = ""
        try:
            fit = calibrate(ref, ref[key].ne(label), age=age, value=value, sample=sample)
        except DataError as exc:
            reason = str(exc)
        for subject, data in held.groupby(sample, observed=True):
            actual = float(data[age].iloc[0])
            reading = float(data[value].mean())
            estimate = float(fit.apply(np.array([reading]))[0]) if fit else np.nan
            rows.append(
                {
                    "sample": subject,
                    "held_group": label,
                    "observed": actual,
                    "reading": reading,
                    "calibrated": estimate,
                    "absolute_error": abs(estimate - actual),
                    "status": reason
                    or ("supported" if np.isfinite(estimate) else "outside reference range"),
                }
            )
    return pd.DataFrame(rows)


def enrich(
    genes: set[str], pathways: Mapping[str, set[str]], *, universe: set[str]
) -> pd.DataFrame:
    """Run one-sided Fisher tests with BH adjustment over supplied, measured gene sets."""
    if not pathways or not genes or not genes <= universe:
        raise DataError(
            "Supply a nonempty selection inside the measured gene universe and gene sets"
        )
    rows = [
        {
            "pathway": name,
            **gene_overlap(genes, members & universe, universe=universe),
            "unmeasured": len(members - universe),
        }
        for name, members in pathways.items()
    ]
    frame = pd.DataFrame(rows)
    frame["q_value"] = stats.false_discovery_control(frame.fisher_p.to_numpy(), method="bh")
    return frame.sort_values(["q_value", "pathway"]).reset_index(drop=True)
