"""Matched test and training panels for explaining a completed recipe comparison."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import results
from ..errors import DataError
from ..genes import gene_importance, ranking_sensitivity, ranking_stability
from ..interpret import _dense, _panel_ids, _shap_values, _summarize
from ..pipeline import load_run, prediction_table
from .combine import combine
from .engine import Benchmark
from .folds import Fold
from .panels import _check_replay
from .plan import Plan
from .transfer.comparison import _comparison_input


@dataclass(frozen=True)
class RecipeExplanations:
    """Held-out mean absolute SHAP scores, identified panels and gene coverage.

    Columns of importance identify recipes. Columns of by_seed identify a
    recipe and training seed. Both tables use the genes fitted in every run.
    Coverage gives the number of fitted and shared genes for each run.
    Panels records the role, fold, sample and observation ID of every draw.
    """

    importance: pd.DataFrame
    by_seed: pd.DataFrame
    design: pd.DataFrame
    panels: pd.DataFrame
    coverage: pd.DataFrame

    def stability(self, *, top: int = 20) -> pd.DataFrame:
        """Count how many recipes place each gene in the top list."""
        scores = {str(name): series for name, series in self.importance.items()}
        ranks = ranking_stability(scores, top=top)
        if any(series.nlargest(top).min() <= 0 for series in scores.values()):
            raise DataError("Reduce top to exclude genes with zero importance")
        return ranks

    def sensitivity(self, *, top: int = 20) -> pd.DataFrame:
        """Compare recipes that differ only in model or preprocessing."""
        scores = {str(name): series for name, series in self.importance.items()}
        return ranking_sensitivity(scores, self.design, top=top)


def _eligible(mask: pd.Series | None, ids: pd.Index) -> pd.Index:
    if mask is None:
        return ids
    if (
        not isinstance(mask, pd.Series)
        or not pd.api.types.is_bool_dtype(mask)
        or mask.isna().any()
        or not mask.index.is_unique
        or len(mask) != len(ids)
        or not ids.isin(mask.index).all()
    ):
        raise DataError("Use one boolean value per observation, indexed by the exact study IDs")
    return ids[mask.reindex(ids).to_numpy(dtype=bool)]


def _draw(
    plan: Plan, per_sample: int, subset: pd.Series | None, background: pd.Series | None, seed: int
) -> pd.DataFrame:
    if (
        type(per_sample) is not int
        or per_sample < 1
        or type(seed) is not int
        or not 0 <= seed < 2**32
    ):
        raise DataError("Choose a positive integer per_sample and a seed between 0 and 2**32 - 1")
    obs, sample = plan.study.cells.obs, plan.study.sample
    assert sample is not None
    test = _eligible(subset, obs.index)
    train = test if background is None else _eligible(background, obs.index)
    groups = obs[sample].astype(str)
    samples = set(groups)
    rng = np.random.default_rng(seed)
    rows = []
    for fold in plan.folds:
        # The fitted configuration records the two reserved groups. Reconcile the
        # training roster before using it for a reference, even on a modified plan.
        roster = fold.train + fold.test + fold.validation
        if len(roster) != len(samples) or set(roster) != samples:
            raise DataError("Training, validation and test samples must partition the study")
        for role, units, eligible in (
            ("test", fold.test, test),
            ("background", fold.train, train),
        ):
            pool = obs.loc[obs.index.isin(eligible) & groups.isin(units)].sort_index()
            if pool.empty:
                raise DataError(f"No eligible {role} observations in fold {fold.number}")
            if pool.groupby(sample, observed=True).size().min() < per_sample:
                raise DataError(
                    f"Too few {role} observations for a sample in fold {fold.number}. "
                    "Reduce per_sample."
                )
            ids = _panel_ids(pool, [sample], per_sample, int(rng.integers(2**32)), {})
            rows.append(
                pd.DataFrame(
                    {
                        "fold": fold.number,
                        "role": role,
                        "sample": groups.loc[ids].to_numpy(),
                        "observation": ids,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def _design(benchmarks: dict[str, Benchmark]) -> pd.DataFrame:
    first = next(iter(benchmarks.values())).plan
    rows = []
    for name, bench in benchmarks.items():
        p = bench.plan
        if p.study.recipe == "scvi":
            raise DataError("Shared SHAP comparisons require uncorrected model inputs")
        if (
            p.study.cells is not first.study.cells
            or p.study.sample != first.study.sample
            or p.study.age != first.study.age
            or p.task != first.task
            or p.folds != first.folds
            or p.seeds != first.seeds
            or len(p.variants) != 1
            or p.weights
        ):
            raise DataError("Explain fixed recipes with identical inputs, folds and training seeds")
        _comparison_input(bench)
        rows.append(
            {"recipe": name, "model": next(iter(p.variants)), "preprocessing": p.study.recipe}
        )
    return pd.DataFrame(rows).set_index("recipe")


def _explain_fold(
    bench: Benchmark,
    fold: Fold,
    panel: pd.DataFrame,
    explainer_seed: int,
) -> dict[int, pd.Series]:
    p = bench.plan
    sample, cells = p.study.sample, p.study.cells
    assert sample is not None
    label = next(iter(p.variants))
    # Reproduce the complete prediction batches, even when only a few cells
    # are explained. This also catches drift outside the sampled panel.
    test = cells[cells.obs[sample].astype(str).isin(fold.test).to_numpy()]
    probes = cells[panel.loc[panel.role.eq("test"), "observation"].tolist()]
    reference = cells[panel.loc[panel.role.eq("background"), "observation"].tolist()]
    scores, predictions = {}, []
    for seed in p.seeds:
        cfg = p.config(fold, seed, label)
        path = results.find_finished(cfg, evaluated=False, adata=cells)
        if path is None:
            raise DataError("Cannot verify the original fit. Check study inputs and saved runs.")
        actual, prep, model = load_run(path, device=p.device)
        if results.fingerprint(actual) != results.fingerprint(cfg):
            raise DataError("Saved fit configuration differs from the study")
        predictions.append(prediction_table(test, model.predict(prep.features(test)), prep))
        device = str(getattr(model, "device", "cpu"))
        values = _shap_values(
            model,
            _dense(prep.features(reference)),
            _dense(prep.features(probes)),
            explainer_seed,
            device=device if device.startswith("cuda") else "cpu",
        )
        scores[seed] = gene_importance(_summarize(values, len(probes), prep, actual))
    _check_replay(
        combine(predictions, p.study.age),
        bench.predictions.loc[test.obs_names],
        sample,
        p.study.age,
    )
    return scores


def explain_recipes(
    benchmarks: dict[str, Benchmark],
    per_sample: int,
    subset: pd.Series | None,
    background: pd.Series | None,
    seed: int,
) -> RecipeExplanations:
    """Explain component fits, weighting folds by their number of eligible test samples."""
    design = _design(benchmarks)
    first = next(iter(benchmarks.values())).plan
    panels = _draw(first, per_sample, subset, background, seed)
    totals: dict[tuple[str, int], pd.Series] = {}
    records = []
    for fold in first.folds:
        panel = panels[panels.fold.eq(fold.number)]
        n = int(panel.role.eq("test").sum())
        for name, bench in benchmarks.items():
            scores = _explain_fold(bench, fold, panel, (seed + fold.number) % 2**32)
            for training_seed, scores_for_fit in scores.items():
                key = name, training_seed
                records.append(
                    {
                        "recipe": name,
                        "fold": fold.number,
                        "seed": training_seed,
                        "fitted_genes": len(scores_for_fit),
                    }
                )
                # Alignment propagates missing features. A missing gene has no measured rank.
                contribution = scores_for_fit * n
                totals[key] = totals[key] + contribution if key in totals else contribution
    by_seed = pd.DataFrame(totals).dropna().sort_index() / int(panels.role.eq("test").sum())
    if by_seed.empty:
        raise DataError("No genes are shared by all the fitted models")
    by_seed.columns.names = ["recipe", "seed"]
    importance = by_seed.T.groupby(level="recipe", sort=False).mean().T
    coverage = pd.DataFrame(records).assign(shared_genes=len(by_seed))
    return RecipeExplanations(importance, by_seed, design, panels, coverage)
