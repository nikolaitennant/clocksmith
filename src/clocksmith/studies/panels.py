"""Replay a proposed gene panel on each fold's held-out samples."""

from __future__ import annotations

import json
from collections.abc import Iterable

import anndata as ad
import numpy as np
import pandas as pd

from .. import results
from ..data.quality import _blocks
from ..errors import DataError
from ..pipeline import load_run, prediction_table
from .combine import combine, probability_columns, sample_scores
from .engine import Benchmark, _components
from .folds import Fold
from .support import training_ranges


def _support(data: ad.AnnData, required: set[str], sample: str) -> pd.Series:
    keep = data.var_names.isin(required)
    if not keep.any():
        raise DataError("No matching genes in the panel for a selected fit")
    empty = pd.Series(False, index=data.obs_names)
    for rows, x in _blocks(data[:, keep]):
        empty.iloc[rows] = np.diff(x.indptr) == 0
    unsupported = empty.groupby(data.obs[sample].astype(str)).all()
    if unsupported.any():
        raise DataError(f"No panel expression for a selected fit in {unsupported.idxmax()!r}")
    return empty


def _paired_scores(
    original: pd.DataFrame, masked: pd.DataFrame, target: str, sample: str
) -> pd.DataFrame:
    key = original[sample].astype(str)
    table = sample_scores(original, target, sample)
    alt = sample_scores(masked, target, sample)
    if "estimate" in table:
        table["panel_estimate"] = alt.estimate
        table["age_shift"] = alt.estimate - table.estimate
        table["abs_shift"] = table.age_shift.abs()
        table["panel_mae"] = alt.mae
    cols = probability_columns(original)
    if cols:
        table["panel_accuracy"] = alt.accuracy
        table["flip_rate"] = original.predicted.ne(masked.predicted).groupby(key).mean()
        movement = (original[cols] - masked[cols]).abs().sum(axis=1) / 2
        table["probability_shift"] = movement.groupby(key).mean()
    return table


def _check_replay(original: pd.DataFrame, saved: pd.DataFrame, sample: str, age: str) -> None:
    # A fold can have a narrower set of categories than the concatenated benchmark.
    labels = [sample, age]
    values = probability_columns(original)
    if values:
        labels.append("predicted")
        if f"expected_{age}" in original:
            values.append(f"expected_{age}")
    else:
        values = ["predicted"]
    if (
        not set(labels + values).issubset(saved)
        or not original[labels].astype(str).equals(saved[labels].astype(str))
        or not np.allclose(original[values], saved[values], rtol=1e-5, atol=1e-6)
    ):
        raise DataError("Could not reproduce the original held-out predictions")


def _replay(result: Benchmark, fold: Fold, panel: set[str]) -> pd.DataFrame:
    p = result.plan
    study = p.study
    sample = study.sample
    assert sample is not None
    test = study.cells.obs[sample].astype(str).isin(fold.test).to_numpy()
    data = study.cells[test]
    masked = data[:, data.var_names.isin(panel)]
    saved = result.predictions.loc[data.obs_names]
    record = p.output / f"validation-{fold.number}.json"
    try:
        winner = json.loads(record.read_text("utf8"))["model"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DataError(f"Cannot verify the saved selection for fold {fold.number}") from exc
    allowed = set(p.variants)
    if p.weights:
        allowed.add("ensemble")
    if (
        not isinstance(winner, str)
        or winner not in allowed
        or not {"clocksmith_fold", "clocksmith_model"}.issubset(saved)
        or set(saved.clocksmith_model) != {winner}
        or set(saved.clocksmith_fold) != {fold.number}
    ):
        raise DataError("Saved selection or fold differs from the benchmark")

    weights = _components(p, winner)
    required: set[str] = set()
    empty = pd.Series(False, index=data.obs_names)
    full, reduced = [], []
    for label in weights:
        intact, limited = [], []
        for seed in p.seeds:
            cfg = p.config(fold, seed, label)
            path = results.find_finished(cfg, evaluated=False, adata=study.cells)
            if path is None:
                raise DataError(
                    "Cannot verify the original fit. Check study inputs and saved runs."
                )
            actual, prep, model = load_run(path, device=p.device)
            if results.fingerprint(actual) != results.fingerprint(cfg):
                raise DataError("Saved fit configuration differs from the study")
            genes = set(prep.genes)
            required.update(genes)
            empty |= _support(masked, genes, sample)
            intact.append(prediction_table(data, model.predict(prep.features(data)), prep))
            scores = model.predict(prep.features(masked, missing_genes="zero"))
            limited.append(prediction_table(masked, scores, prep))
        full.append(combine(intact, study.age))
        reduced.append(combine(limited, study.age))
    original = combine(full, study.age, list(weights.values()))
    after = combine(reduced, study.age, list(weights.values()))
    _check_replay(original, saved, sample, study.age)

    table = _paired_scores(original, after, study.age, sample)
    table["empty_cells"] = empty.groupby(data.obs[sample].astype(str)).sum()
    return table.assign(
        fold=fold.number,
        model=winner,
        required_genes=len(required),
        missing_genes=len(required - panel),
    )


def panel_sensitivity(result: Benchmark, genes: Iterable[str]) -> pd.DataFrame:
    """Compare paired source predictions without fitting on the proposed panel."""
    study = result.plan.study
    if study.recipe == "scvi":
        raise DataError("Frozen scVI requires the complete encoder gene set")
    names = [genes] if isinstance(genes, str) else list(genes)
    if (
        not names
        or any(not isinstance(x, str) or not x or x.strip() != x for x in names)
        or len(names) != len(set(names))
    ):
        raise DataError("Supply unique, nonempty gene IDs without surrounding whitespace")
    if not result.predictions.index.equals(study.cells.obs_names):
        raise DataError("Held-out rows differ from the study")
    panel = set(names)
    rows = [_replay(result, fold, panel) for fold in result.plan.folds]
    table = pd.concat(rows, verify_integrity=True).sort_index()
    if table.cells.sum() != len(result.predictions):
        raise DataError("Expected one held-out prediction per study row")
    return training_ranges(result.plan, table) if "estimate" in table else table
