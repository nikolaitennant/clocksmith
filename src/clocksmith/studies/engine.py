"""Resumable validation-based selection with one untouched prediction per row."""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from ..config import Config
from ..data import io
from ..data.checks import inspect_cells
from ..errors import ConfigError, DataError
from ..pipeline import load_run, predict, prediction_table, train
from .combine import combine, score
from .folds import Fold
from .plan import MINIMIZE, Models, Plan, plan
from .study import Study

if TYPE_CHECKING:
    from .transfer import Clock


@dataclass
class Benchmark:
    """A completed validation queue, its choices and outer test predictions."""

    plan: Plan
    validation: pd.DataFrame
    choices: pd.DataFrame
    predictions: pd.DataFrame

    def leaderboard(self) -> pd.DataFrame:
        """Rank by mean validation score across folds, breaking ties by plan order."""
        means = self.validation.drop(columns="fold").groupby("model", sort=False).mean()
        return means.sort_values(
            self.plan.objective, ascending=self.plan.objective in MINIMIZE, kind="stable"
        )

    def best(self) -> Clock:
        """Load the leading recipe averaged across saved folds and seeds for new studies."""
        from .transfer import load_clock

        return load_clock(self.plan.output)

    def scores(self) -> dict[str, float]:
        """Report the outer performance of the selection procedure."""
        s = self.plan.study
        assert s.sample is not None
        return score(self.predictions, s.age, s.sample)

    def panel_sensitivity(self, genes: Iterable[str]) -> pd.DataFrame:
        """Replay the held-out samples using only genes on a proposed panel.

        Pass the gene IDs measured by the other assay. Each fold uses its
        original selected fits and zero-fills missing inputs before applying
        the stored preprocessing. No models are trained or reselected.

        Return one row per sample. Numeric shifts are panel minus intact
        sample means, in the original units. Classification also reports
        changed calls and total variation in probabilities, averaged over
        cells. This checks sensitivity to missing genes on the source data.
        Evaluate transfer separately on independent samples.
        """
        from .panels import panel_sensitivity

        return panel_sensitivity(self, genes)

    def report(self) -> Path:
        """Write or refresh all study tables, figures, model card and methods."""
        from .report import write_benchmark

        return write_benchmark(self)


def _fit_fold(p: Plan, fold: Fold) -> dict[str, list[Path]]:
    paths: dict[str, list[Path]] = {k: [] for k in p.variants}
    for seed in p.seeds:
        for label in p.variants:
            cfg = p.config(fold, seed, label)
            if p.study.recipe == "scvi":
                from ..batch_correction import batch_correct

                if not (io.dataset_dir(cfg) / io.BATCH_CORRECTED_FILE).exists():
                    batch_correct(cfg, p.study.cells)
                cfg = cfg.with_overrides({"data.batch_corrected": True})
            start = perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                try:
                    result = train(
                        data=p.study.cells, config=cfg, evaluate_after=False, skip_existing=True
                    )
                except ConvergenceWarning as exc:
                    raise ConfigError(
                        f"{label} did not converge in fold {fold.number}, seed {seed}. "
                        "Review scaling, iterations and regularization before comparing it."
                    ) from exc
            timing = result.run_dir / "fit-seconds.txt"
            if not timing.exists():
                timing.write_text(str(perf_counter() - start), encoding="utf8")
            paths[label].append(result.run_dir)
    return paths


def _readout(p: Plan, fold: Fold, paths: list[Path], ids: tuple[str, ...]) -> pd.DataFrame:
    study = p.study
    mask = study.cells.obs[study.sample].astype(str).isin(ids).to_numpy()
    frames = []
    for path, seed in zip(paths, p.seeds, strict=True):
        cells = study.cells
        if study.recipe == "scvi":
            cfg = p.config(fold, seed, next(iter(p.variants)))
            cells = io.load(cfg.with_overrides({"data.batch_corrected": True}))
            _, prep, model = load_run(path, device=p.device)
            subset = cells[mask]
            frame = prediction_table(subset, model.predict(prep.features(subset)), prep)
        else:
            frame = predict(path, cells[mask], device=p.device)
        if not frame.index.equals(study.cells.obs_names[mask]):
            raise DataError("Prediction rows differ from the declared cohort")
        frames.append(frame)
    return combine(frames, study.age)


def _locked_selection(
    p: Plan, fold: Fold, paths: dict[str, list[Path]]
) -> tuple[str, pd.DataFrame]:
    s = p.study
    assert s.sample
    tables = {k: _readout(p, fold, v, fold.validation) for k, v in paths.items()}
    if p.weights:
        tables["ensemble"] = combine(list(tables.values()), s.age, [p.weights[k] for k in paths])
    board = pd.DataFrame(
        [
            {"fold": fold.number, "model": label, **score(t, s.age, s.sample)}
            for label, t in tables.items()
        ]
    )
    winner = str(
        board.sort_values(p.objective, ascending=p.objective in MINIMIZE, kind="stable").iloc[0][
            "model"
        ]
    )
    path = p.output / f"validation-{fold.number}.json"
    record = {"model": winner, "objective": p.objective, "scores": board.to_dict(orient="records")}
    if path.exists() and json.loads(path.read_text("utf8"))["model"] != winner:
        raise DataError("Saved selection changed on resume. Check run integrity and device.")
    path.write_text(json.dumps(record, indent=2), encoding="utf8")
    return winner, board


def _components(p: Plan, winner: str) -> dict[str, float]:
    return p.weights if winner == "ensemble" else {winner: 1.0}


def _test(p: Plan, fold: Fold, paths: dict[str, list[Path]], winner: str) -> pd.DataFrame:
    weights = _components(p, winner)
    frames = [_readout(p, fold, paths[k], fold.test) for k in weights]
    table = combine(frames, p.study.age, list(weights.values()))
    table["clocksmith_fold"] = fold.number
    table["clocksmith_model"] = winner
    return table


def _manifest(result: Benchmark, all_paths: list[dict[str, list[Path]]]) -> None:
    p = result.plan
    s = p.study
    assert s.sample is not None
    choice = str(result.leaderboard().index[0])
    weights = _components(p, choice)
    members = [
        {"run": path.relative_to(p.output).as_posix(), "weight": w, "model": name}
        for paths in all_paths
        for name, w in weights.items()
        for path in paths[name]
    ]
    costs = []
    for fold, folders in enumerate(all_paths, 1):
        for label, dirs in folders.items():
            for seed, folder in zip(p.seeds, dirs, strict=True):
                log = json.loads((folder / "run.json").read_text("utf8"))
                costs.append(
                    {
                        "fold": fold,
                        "model": label,
                        "seed": seed,
                        "seconds": float((folder / "fit-seconds.txt").read_text("utf8")),
                        "run": folder.relative_to(p.output).as_posix(),
                        "warnings": " | ".join(log.get("training_warnings", [])),
                    }
                )
    pd.DataFrame(costs).to_csv(p.output / "fits.csv", index=False)
    manifest = {
        "format": 1,
        "recipe": choice,
        "target": s.age,
        "task": p.task,
        "sample": s.sample,
        "units": s.units,
        "preprocessing": s.recipe,
        "aggregation": s.aggregation,
        "cell_type": s.cell_type,
        "details": p.details,
        # A pooled study builds its internal X from the original expression layer.
        "expression": (s.parent or s).decisions.get("layer") or "X",
        "training_samples": sorted(s.cells.obs[s.sample].astype(str).unique()),
        "ages": sorted(s.cells.obs[s.age].astype(str).unique()),
        "members": members,
        "objective": p.objective,
        "validation": result.leaderboard().loc[choice].to_dict(),
        "input": (p.output / "study.sha256").read_text("utf8"),
    }
    (p.output / "clock.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


def run_plan(p: Plan) -> Benchmark:
    """Run or resume a validated plan and automatically render the evidence."""
    p.initialize()
    s = p.study
    assert s.sample is not None
    if s.parent:
        s.parent.report(p.output / "input-cells")
    s.report(p.output)
    validation = []
    choices = []
    predictions = []
    all_paths = []
    for fold in p.folds:
        paths = _fit_fold(p, fold)
        winner, board = _locked_selection(p, fold, paths)
        table = _test(p, fold, paths, winner)
        choices.append(
            {
                "fold": fold.number,
                "selected": winner,
                "samples": len(fold.test),
                **score(table, s.age, s.sample),
            }
        )
        validation.append(board)
        predictions.append(table)
        all_paths.append(paths)
    held = pd.concat(predictions, verify_integrity=True)
    if set(held.index) != set(s.cells.obs_names):
        raise DataError("The outer folds did not score each eligible cell exactly once")
    result = Benchmark(
        p,
        pd.concat(validation, ignore_index=True),
        pd.DataFrame(choices),
        held.loc[s.cells.obs_names],
    )
    _manifest(result, all_paths)
    result.report()
    return result


def benchmark(study: Study, models: Models = ("ridge", "mlp", "cnn"), **options: Any) -> Benchmark:
    """Compare recipes and their ensemble with held-out biological units.

    Use plan(study, ...).preview() to inspect the queue without training.
    """
    return run_plan(plan(study, models, **options))


def train_by(
    study: Study, group: str, *, output: str | Path = "results/groups", **options: Any
) -> dict[str, Benchmark]:
    """Fit separate clocks per observed group and document infeasible designs."""
    if group not in study.cells.obs or study.cells.obs[group].isna().any():
        raise DataError("Choose a complete annotation for subgroup training")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    results = {}
    values = study.cells.obs[group].astype(str)
    for i, name in enumerate(sorted(values.unique())):
        cells = study.cells[values.eq(name).to_numpy()].copy()
        folder = root / f"group-{i + 1}"
        row = {"group": name, "cells": cells.n_obs, "output": folder.name}
        audit = study.audit.loc[cells.obs_names].copy()
        cfg = Config().with_overrides(study.settings)
        report = inspect_cells(cells, cfg, sample=study.sample, batch=study.batch, profiles=True)
        sub = replace(study, cells=cells, audit=audit, source=None, check=report)
        try:
            queue = plan(sub, output=folder, **options)
        except DataError as exc:
            rows.append({**row, "status": "skipped", "reason": str(exc)})
            continue
        results[name] = run_plan(queue)
        rows.append({**row, "status": "complete", **results[name].scores()})
    pd.DataFrame(rows).to_csv(root / "groups.csv", index=False)
    return results
