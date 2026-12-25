"""Held-out performance, model selection, controls and study methods."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..._version import __version__
from ..combine import bootstrap, probability_columns, sample_scores, score
from ..controls import controls, permutation_check
from ..support import study_support, training_ranges
from . import common

if TYPE_CHECKING:
    from ..engine import Benchmark
    from ..study import Study


def _by_group(result: Benchmark) -> pd.DataFrame:
    s = result.plan.study
    assert s.sample
    table = result.predictions
    fields = [s.age, s.sex, s.batch, s.cell_type, "tissue"]
    rows = []
    for field in dict.fromkeys(k for k in fields if k and k in table):
        for key, sub in table.groupby(field, observed=True):
            metrics = score(sub, s.age, s.sample)
            rows.append(
                {
                    "field": field,
                    "level": key,
                    "cells": len(sub),
                    "samples": sub[s.sample].nunique(),
                    **{k: v for k, v in metrics.items() if k.startswith("unit_")},
                }
            )
    return pd.DataFrame(rows)


def _input_methods(study: Study) -> str:
    """Count cells before filtering, after QC and after the pooling cutoff."""
    source = study.parent or study
    thresholds = source.decisions["qc"]
    if thresholds:
        rules = ", ".join(f"`{key}={value}`" for key, value in thresholds.items())
        qc = f"Quality filters ({rules}) retained {len(source.cells):,} of {len(source.audit):,}"
    else:
        qc = f"No quality thresholds were applied to the {len(source.audit):,} input"
    if study.parent is None:
        return f"{qc} profiles."

    assert study.aggregation is not None
    group = f"`{study.sample}`"
    if study.aggregation["by_cell_type"]:
        group += f" and `{study.cell_type}`"
    minimum = study.aggregation["min_cells"]
    contributing = int(study.cells.obs["n_cells"].sum())
    return (
        f"{qc} cells. Counts were summed within each group defined by {group}. "
        f"The minimum group size was {minimum}. "
        f"A total of {contributing:,} cells contributed to {len(study.cells):,} pooled profiles."
    )


def _methods(result: Benchmark, units: pd.DataFrame) -> str:
    p = result.plan
    s = p.study
    scaling = {
        "auto": "Selected counts were scaled per row to 10,000 and log1p transformed.",
        "log": "Selected counts were scaled per row to 10,000 and log1p transformed.",
        "scvi": (
            "scVI was fitted on each training partition using the specified batch. "
            "Corrected counts were log1p transformed and standardized using training moments."
        ),
        "raw": "Counts were used without log transformation.",
        "manual": "Expression was supplied in its analysis scale.",
    }
    models = ", ".join(p.variants)
    ensemble = " A fixed-weight ensemble was also eligible." if p.weights else ""
    seeds = ", ".join(map(str, p.seeds))
    fitting = (
        f"Predictions were averaged across random seeds {seeds}."
        if len(p.seeds) > 1
        else f"The model seed was {seeds}."
    )
    metric = (
        "For each sample we averaged the predictions before computing the absolute age error."
        if p.task == "regression"
        else "Accuracy is the mean of the within-sample fractions classified correctly."
    )
    if p.task == "classification" and "mae" in units:
        metric += (
            " Age estimates use class probabilities as weights. We averaged estimates within "
            "each sample before measuring absolute error."
        )
    return f"""# Methods draft

{_input_methods(s)}

Clocksmith {__version__} evaluated {len(result.predictions):,} profiles across
{len(units):,} distinct `{s.sample}` IDs. The target was `{s.age}` ({s.units}).
{scaling[s.recipe]}
The input comprised {s.cells.n_vars:,} features. The requested number of highly variable genes
was {s.settings["genes.highly_variable"] or "unrestricted"}. Learned transformations were
fitted within training partitions.

We assigned whole {s.sample} groups to {len(p.folds)} test folds. In each rotation the
following fold was used for validation. Remaining groups were used for fitting.
We evaluated {models} for {p.task}. {fitting}{ensemble} The
validation objective was `{p.objective}`. Only the selected recipe in each rotation was evaluated
on that rotation's test samples.

Reported outer scores describe this selection procedure. {metric}
Intervals use 2,000 percentile bootstrap resamples of held-out samples with fixed
predictions. They omit training variability. Repeated cells, folds and seeds do not add
independent samples. An age prediction alone cannot establish a rate of aging.

The frozen clock pools the recipe with the best mean validation score across folds, using its
saved fits. Assess it on an independent cohort before making a transfer claim.
"""


def _diagnostics(result: Benchmark) -> str:
    path = result.plan.output
    pred = result.predictions
    cols = probability_columns(pred)
    if not cols:
        return ""
    y = pred[result.plan.study.age].astype(str)
    cm = pd.crosstab(y, pred.predicted)
    cm.to_csv(path / "confusion.csv")
    levels = pred[cols].max(axis=1)
    df = pd.DataFrame({"confidence": levels, "correct": pred.predicted.eq(y)})
    bins = df.groupby(
        pd.cut(levels, np.linspace(0, 1, 11).tolist(), include_lowest=True), observed=True
    )
    cal = bins.agg(
        rows=("correct", "size"),
        mean_confidence=("confidence", "mean"),
        accuracy=("correct", "mean"),
    )
    cal.to_csv(path / "reliability.csv", index_label="bin")
    return (
        "<h2>Confusion matrix</h2>"
        + common.table(cm.reset_index())
        + "<h2>Confidence and accuracy</h2>"
        + common.table(cal.reset_index(drop=True))
    )


def _held_out_results(result: Benchmark, units: pd.DataFrame, unit_intervals: pd.DataFrame) -> str:
    p = result.plan
    body = (
        "<h2>Performance on unseen samples</h2><p>Each sample was held out once. "
        "Intervals resample whole samples and keep the fitted models fixed.</p>"
    )
    if p.task == "regression":
        body += (
            f"<p><strong>{units.estimate_outside.sum()} of {len(units)} sample estimates</strong> "
            "fell outside the training age range for their fold. "
            f"The observed age fell outside that range for {units.observed_outside.sum()} "
            f'of {len(units)} samples. See <a href="samples.csv">samples.csv</a> for the '
            "limits and original estimates. All estimates contribute to the errors.</p>"
        )
    body += common.age_bias(units, p.study.units)
    body += common.table(unit_intervals) + common.sample_plot(units, p.output, p.study.units)
    return body


def _control_comparison(result: Benchmark, ctrl: pd.DataFrame) -> str:
    p = result.plan
    regression = p.task == "regression"
    metric = "unit_mae" if regression else "unit_accuracy"
    clock = result.scores()[metric]
    baseline = ctrl.groupby("control")[[metric]].mean()
    as_good = baseline[metric] <= clock if regression else baseline[metric] >= clock
    caution = []
    if as_good.any():
        caution.append(
            "Controls matching or beating the clock on the same test samples include "
            + ", ".join(baseline.index[as_good])
            + ". Check for confounding."
        )
    if regression:
        label = f"Mean absolute error ({p.study.units})"
        meaning = "Lower is better. Predictions are averaged within each sample before scoring."
    else:
        label = "Mean accuracy"
        meaning = "Higher is better. Accuracy is calculated within each sample first."
    comparison = pd.concat([pd.Series({"Clock": clock}), baseline[metric]])
    comparison = comparison.rename(
        index={
            "median": "Training median",
            "training_mean": "Training mean",
            "majority": "Training majority",
            "depth": "Sequencing depth",
        }
    )
    return (
        f"<h2>Simple controls</h2><p>{meaning} Each sample has equal weight.</p>"
        + common.table(comparison.rename_axis("Predictor").reset_index(name=label))
        + common.warnings(caution)
        + "<p>Depth uses log(1 + median total counts per sample). Depth, batch and "
        "composition predictors use training-fold means and standard deviations. "
        "Controls were excluded from model selection. See "
        '<a href="controls.csv">controls.csv</a> for training matches and fallbacks.</p>'
    )


def _feature_ranges(result: Benchmark) -> str:
    support = study_support(result.plan)
    support.to_csv(result.plan.output / "feature-support.csv")
    return (
        "<h2>Feature ranges</h2><p>Sample means of the supplied inputs, before model "
        "transforms. Largest absolute deviations in training standard deviations are shown "
        "first. Training constants that change are counted separately. A range violation "
        "alone does not invalidate a prediction. "
        '<a href="feature-support.csv">All test samples</a></p>'
        + common.table(support.sort_values("max_abs_z", ascending=False).reset_index(), 5)
    )


def _study_header(result: Benchmark, samples: int) -> str:
    p = result.plan
    s = p.study
    body = (
        f"<p>{samples:,} held-out samples · {len(result.predictions):,} "
        f"profiles · {len(p.folds)} folds · {p.preview()['fits']} fits</p>"
    )
    if source := p.details.get("source"):
        body += f"<p>{escape(str(source))}</p>"
    if len(p.variants) > 1:
        body += (
            "<p>In each fold, validation samples chose the recipe used on the test samples. "
            "The test scores below measure that selection process. To get a test score for "
            "each recipe, run each one separately using the same folds.</p>"
        )
    body += common.warnings(list(s.check.warnings))
    if s.parent:
        body += '<p><a href="input-cells/review.html">Review input cells</a>.</p>'
        body += common.warnings(list(s.parent.check.warnings))
    return body


def write_benchmark(result: Benchmark) -> Path:
    """Create a standalone report without uploading any research data."""
    p = result.plan
    s = p.study
    assert s.sample is not None
    path = p.output
    if s.aggregation_audit is not None:
        s.aggregation_audit.to_csv(path / "bulk-inclusion.csv", index_label="observation")
    units = sample_scores(result.predictions, s.age, s.sample)
    unit_intervals = bootstrap(units)
    if p.task == "regression":
        units = training_ranges(p, units)
    per_group = _by_group(result)
    board = result.leaderboard()
    ctrl = controls(p)
    checks = _control_comparison(result, ctrl)
    result.predictions.to_csv(path / "predictions.csv", index_label="observation")
    units.to_csv(path / "samples.csv")
    board.to_csv(path / "leaderboard.csv")
    for name, frame in (
        ("validation", result.validation),
        ("outer", result.choices),
        ("by-group", per_group),
        ("intervals", unit_intervals),
        ("controls", ctrl),
    ):
        frame.to_csv(path / f"{name}.csv", index=False)
    if p.permutations:
        permutation_check(units, p.permutations).to_csv(path / "permutations.csv", index=False)
    for name, obj in (
        ("versions", common.versions()),
        ("scores", result.scores()),
        ("plan", p.preview()),
    ):
        (path / f"{name}.json").write_text(json.dumps(obj, indent=2), encoding="utf8")
    (path / "methods.md").write_text(_methods(result, units), encoding="utf8")
    (path / "model-card.md").write_text(result.best().describe_markdown(), encoding="utf8")
    body = _study_header(result, len(units))
    fits = pd.read_csv(path / "fits.csv", keep_default_na=False)
    warnings = fits.loc[fits.warnings.ne(""), "warnings"].nunique()
    if warnings:
        body += f'<p>Review {warnings} warnings in <a href="fits.csv">fits.csv</a>.</p>'
    body += checks
    body += _held_out_results(result, units, unit_intervals)
    body += (
        f"<h2>Validation ranking</h2><p>Ranked by {escape(p.objective)}. The saved "
        f"recipe is {escape(str(board.index[0]))}. Its pooled predictions need an "
        "independent evaluation.</p>"
    )
    cost = fits.groupby("model").seconds.sum().rename("fit_seconds")
    body += common.table(board.join(cost).reset_index())
    if "ensemble" in board.index:
        body += "<p>Ensembles reuse their component fits. The times exclude prediction.</p>"
    body += "<h2>Test results by fold</h2>" + common.table(result.choices)
    body += _feature_ranges(result)
    body += "<h2>Where the clock struggles</h2>" + common.table(
        units.sort_values(
            "mae" if "mae" in units else "accuracy", ascending="mae" not in units
        ).reset_index(),
        10,
    )
    body += _diagnostics(result) + "<h2>Performance by subgroup</h2>" + common.table(per_group)
    body += (
        "<p>Use the cohort review to check replication and confounding. These "
        "research estimates cannot establish a biological aging rate or treatment "
        "effect.</p>"
    )
    command = "clocksmith study study.yaml"
    if s.source is None:
        command += " --data PATH_TO_ORIGINAL_INPUT"
    (path / "reproduce.txt").write_text(
        "From this study folder, using the same environment and inputs, run\n" + command + "\n",
        encoding="utf8",
    )
    links = sorted(f.name for f in path.iterdir() if f.is_file() and f.name != "index.html")
    return common.page(path / "index.html", "Grouped clock study", body, links)
