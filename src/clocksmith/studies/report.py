"""Portable HTML, editable tables and vector figures generated from run records."""

from __future__ import annotations

import base64
import filecmp
import json
import platform
from html import escape
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .._version import __version__
from ..errors import DataError
from .combine import bootstrap, probability_columns, sample_scores, score
from .controls import controls, permutation_check
from .support import study_support, training_ranges

if TYPE_CHECKING:
    from .engine import Benchmark
    from .study import Study
    from .transfer import TransferResult

CSS = """
*{box-sizing:border-box}body{background:#f5f5ef;color:#152f35;font:16px/1.6 system-ui;
margin:0 auto;padding:4vw;max-width:1240px}header{border-top:6px solid #13776a;
padding-top:18px}h1,h2{font:normal 2rem/1.12 Georgia,serif;letter-spacing:-.03em}
h1{font-size:clamp(38px,6vw,72px);margin:28px 0 16px}h2{margin:38px 0 12px}
p{max-width:85ch;margin:.6em 0}a{color:#006658;text-underline-offset:3px}
b{color:#006658;font-size:12px;text-transform:uppercase;letter-spacing:.14em}
div{overflow:auto;background:white;border-radius:8px;padding:10px 18px;margin:12px 0}
table{border-collapse:collapse;text-align:left;white-space:nowrap;
font:14px/1.6 system-ui;font-variant-numeric:tabular-nums;width:100%}
td,th{padding:8px 12px;border-bottom:1px solid #e4e8df;text-align:right}
td:first-child,th:first-child{text-align:left}th{color:#36635c}
img{display:block;width:100%;max-width:900px;margin:1em auto}
aside{color:#774220;background:#ffebcc;border-left:4px solid #b15320;padding:10px 16px}
@media print{div{overflow:visible}table{white-space:normal;font-size:9px}img{max-width:680px}}
"""


def _table(frame: pd.DataFrame, limit: int = 30) -> str:
    note = (
        f"<p>Showing the first {limit} of {len(frame):,} rows. See the CSV for all rows.</p>"
        if len(frame) > limit
        else ""
    )
    return (
        "<div>"
        + frame.head(limit).to_html(
            index=False, escape=True, border=0, na_rep="—", float_format=lambda x: f"{x:,.4f}"
        )
        + "</div>"
        + note
    )


def _page(path: Path, title: str, body: str, links: list[str]) -> Path:
    nav = " &nbsp; · &nbsp; ".join(f'<a href="{escape(name)}">{escape(name)}</a>' for name in links)
    path.write_text(
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{escape(title)} |
Clocksmith</title>
<style>{CSS}</style><header><b>Clocksmith &nbsp; / &nbsp; {escape(__version__)}</b>
<h1>{escape(title)}</h1></header><main>{body}</main><h2>Files</h2><nav>{nav}</nav></html>""",
        encoding="utf8",
    )
    return path


def _warnings(items: list[str]) -> str:
    if not items:
        return ""
    return "<aside>" + "".join(f"<p>{escape(x)}</p>" for x in items) + "</aside>"


def write_review(s: Study, path: Path, summary: dict[str, Any]) -> Path:
    """Save all inclusion decisions and show retention by annotation."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "checks.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf8")
    s.audit.to_csv(path / "inclusion.csv", index_label="observation")
    s.retention().to_csv(path / "retention.csv")
    keep = s.audit.keep
    fields = list(dict.fromkeys(x for x in [s.age, s.batch, s.sex, s.cell_type] if x))
    rows = []
    for key in fields:
        for label, group in keep.groupby(s.audit["obs." + key], observed=True):
            rows.append(
                {
                    "field": key,
                    "level": label,
                    "input": len(group),
                    "retained": int(group.sum()),
                    "excluded": int((~group).sum()),
                }
            )
    by = pd.DataFrame(rows)
    by.to_csv(path / "retention-by-group.csv", index=False)
    body = (
        f"<p>{len(keep):,} input rows · {int(keep.sum()):,} retained · "
        f"{s.cells.n_vars:,} genes · {s.check.n_samples or 'unknown'} samples</p>"
    )
    body += _warnings(list(s.check.warnings))
    body += "<h2>Retention by annotation</h2>" + _table(by)
    body += "<h2>Individual samples</h2>" + _table(s.retention().reset_index())
    return _page(
        path / "review.html",
        "Cohort review",
        body,
        ["checks.json", "inclusion.csv", "retention.csv", "retention-by-group.csv"],
    )


def _figure(fig: Figure, folder: Path, name: str, alt: str) -> str:
    fig.savefig(folder / (name + ".svg"), format="svg", bbox_inches="tight")
    png = folder / (name + ".png")
    fig.savefig(png, dpi=180, bbox_inches="tight")
    image = base64.b64encode(png.read_bytes()).decode()
    return f'<img alt="{escape(alt)}" src="data:image/png;base64,{image}">'


def _age_bias(units: pd.DataFrame, units_name: str) -> str:
    """Describe both error directions alongside the absolute error."""
    if "error" not in units:
        return ""
    errors = units["error"]
    label = escape(units_name)
    return (
        f"<p>Across {len(errors)} samples, {errors.gt(0).sum()} estimates were above "
        f"the recorded age, {errors.lt(0).sum()} below and {errors.eq(0).sum()} equal. "
        "Counts use unrounded sample means. "
        f"The mean signed error (estimate minus age) was {errors.mean():+.3g} {label}. "
        f"The mean absolute error was {errors.abs().mean():.3g} {label}. "
        "Check the pattern across ages. Opposite errors can cancel in the signed mean.</p>"
    )


def _sample_plot(units: pd.DataFrame, folder: Path, units_name: str) -> str:
    fig = Figure(figsize=(8, 3.5), layout="constrained")
    ax = fig.subplots()
    if "estimate" in units:
        x = pd.to_numeric(units.observed)
        ax.plot([x.min(), x.max()], [x.min(), x.max()], ls="--", color="#968571")
        ax.scatter(x, units.estimate, color="#087968", s=56, alpha=0.78, edgecolor="white")
        ax.set_xlabel(f"Observed age ({units_name})")
        ax.set_ylabel("Mean clock reading")
    else:
        order = units.sort_values("accuracy")
        ax.bar(range(len(order)), order.accuracy, color="#087968")
        ax.set_xlabel("Samples, ordered by accuracy")
        ax.set_ylabel("Fraction correct")
        ax.set_ylim(0, 1.02)
    ax.spines[["right", "top"]].set_visible(False)
    return _figure(fig, folder, "samples", "One held-out prediction summary per sample")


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


def _versions() -> dict[str, str]:
    packages = {"python": platform.python_version(), "clocksmith": __version__}
    for name in (
        "numpy",
        "scipy",
        "pandas",
        "anndata",
        "scanpy",
        "scikit-learn",
        "torch",
        "scvi-tools",
        "xgboost",
    ):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return packages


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
        + _table(cm.reset_index())
        + "<h2>Confidence and accuracy</h2>"
        + _table(cal.reset_index(drop=True))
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
    body += _age_bias(units, p.study.units)
    body += _table(unit_intervals) + _sample_plot(units, p.output, p.study.units)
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
        + _table(comparison.rename_axis("Predictor").reset_index(name=label))
        + _warnings(caution)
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
        + _table(support.sort_values("max_abs_z", ascending=False).reset_index(), 5)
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
    body += _warnings(list(s.check.warnings))
    if s.parent:
        body += '<p><a href="input-cells/review.html">Review input cells</a>.</p>'
        body += _warnings(list(s.parent.check.warnings))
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
        ("versions", _versions()),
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
    body += _table(board.join(cost).reset_index())
    if "ensemble" in board.index:
        body += "<p>Ensembles reuse their component fits. The times exclude prediction.</p>"
    body += "<h2>Test results by fold</h2>" + _table(result.choices)
    body += _feature_ranges(result)
    body += "<h2>Where the clock struggles</h2>" + _table(
        units.sort_values(
            "mae" if "mae" in units else "accuracy", ascending="mae" not in units
        ).reset_index(),
        10,
    )
    body += _diagnostics(result) + "<h2>Performance by subgroup</h2>" + _table(per_group)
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
    return _page(path / "index.html", "Grouped clock study", body, links)


def write_transfer(result: TransferResult, folder: Path) -> Path:
    """Render in isolation. Only extend a report for the same predictions."""
    folder.mkdir(parents=True, exist_ok=True)
    if any((folder / name).exists() for name in ("study.sha256", "clock.json", "run.json")):
        raise DataError("This folder contains a fitted clock. Choose a new transfer folder.")
    names = [name.casefold() for name in result.tables]
    if (
        any(not name.isidentifier() for name in names)
        or "predictions" in names
        or len(set(names)) != len(names)
    ):
        raise DataError("Choose unique table names without spaces or path separators.")
    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        _render_transfer(result, stage)
        files = {f.name for f in stage.iterdir()}
        identity = {
            "source": result.provenance,
            "target": result.target,
            "sample": result.sample,
            "units": result.units,
        }
        marker = folder / "transfer.json"
        collisions = {name for name in files if (folder / name).exists()}
        previous: set[str] = set()
        error = "Different results already exist here. Choose a new transfer folder."
        if marker.exists():
            try:
                saved = json.loads(marker.read_text("utf8"))
                previous = set(saved.pop("files"))
            except (ValueError, AttributeError, KeyError, TypeError) as exc:
                raise DataError(error) from exc
            if saved != identity or not previous <= files or "predictions.csv" not in previous:
                raise DataError(error)
        if collisions != previous or any(
            not filecmp.cmp(folder / name, stage / name, shallow=False)
            for name in previous
            if name.endswith(".csv") or name == "compatibility.json"
        ):
            raise DataError(error)
        for name in sorted(files):
            (stage / name).replace(folder / name)
        marker.write_text(json.dumps({**identity, "files": sorted(files)}, indent=2), "utf8")
    return folder / "index.html"


def _query_methods(check: dict[str, Any]) -> list[str]:
    notes = []
    if "layer" in check:
        notes.append(f"The query expression source was {check['layer']}.")
    pooling = check.get("aggregation")
    if pooling:
        if pooling["preaggregated"]:
            notes.append(
                f"The query supplied {check['rows']} pooled profiles for {check['samples']} "
                "samples. The original sample count and exclusions are unknown."
            )
        else:
            notes.append(
                f"The {pooling['min_cells']}-cell minimum retained "
                f"{check['samples']} of {pooling['input_samples']} samples and "
                f"{check['rows']} of {pooling['input_profiles']} pooled profiles. "
                "Each score uses the retained profiles only."
            )
    return notes


def _transfer_bias(result: TransferResult) -> str:
    """Include labeled imports even when they have no validation tables."""
    if "samples" in result.tables:
        return _age_bias(result.tables["samples"], result.units)
    if result.target not in result.predictions or result.sample is None:
        return ""
    try:
        _, samples = result._scored_samples()
    except DataError as exc:
        return _warnings([f"Sample errors unavailable. {exc}"])
    return _age_bias(samples, result.units)


def _render_transfer(result: TransferResult, folder: Path) -> Path:
    """Save native scores, coverage, censoring and independent-unit estimates."""
    result.predictions.to_csv(folder / "predictions.csv", index_label="observation")
    (folder / "compatibility.json").write_text(
        json.dumps(result.compatibility, indent=2), encoding="utf8"
    )
    (folder / "versions.json").write_text(json.dumps(_versions(), indent=2), encoding="utf8")
    body = (
        f"<p>{escape(result.provenance)} · {len(result.predictions):,} profiles · "
        f"{escape(result.units)}</p>"
    )
    body += _warnings(result.compatibility.get("warnings", []))
    body += _transfer_bias(result)
    if "coverage" in result.compatibility:
        body += f"<p>Model gene coverage {result.compatibility['coverage']:.1%}</p>"
    methods = [
        "# Transfer methods",
        f"Clocksmith {__version__} used {len(result.predictions):,} profiles. "
        f"Source {result.provenance}.",
        f"The response was {result.target} in {result.units}. Sample identifier "
        f"was {result.sample}.",
        "Native contrasts average within independent samples before comparison. A "
        "difference in clock readings does not establish a change in aging rate.",
    ]
    for note in _query_methods(result.compatibility):
        methods.append(note)
        body += "<p>" + escape(note) + "</p>"
    for name, table in result.tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
        body += "<h2>" + escape(name.replace("_", " ").title()) + "</h2>"
        if name == "calibration_summary":
            body += (
                "<p>Coverage includes every eligible control. Group MAE gives each "
                "represented group equal weight. Matched group MAE uses only the same "
                "controls supported by all three methods. Missing groups contribute "
                "to coverage only. The linear fit can extrapolate.</p>"
            )
            methods.append(
                "Native sample means, a linear fit of age on those means and a bounded "
                "inverse curve were compared with one control group held out at a time. "
                "Matched errors average within group first, then across represented groups."
            )
        if name == "calibration_groups":
            absent = table.loc[table.retained.eq(0)]
            if not absent.empty:
                body += _warnings(
                    [
                        f"{method} had no supported controls in "
                        f"{', '.join(rows.held_group.astype(str))}."
                        for method, rows in absent.groupby("method")
                    ]
                )
        if name == "prediction_intervals":
            first = table.iloc[0]
            note = (
                f"Split conformal intervals target {first['coverage']:.1%} marginal coverage. "
                f"The radius uses {int(first['n_calibration'])} independent calibration samples. "
                "These intervals assume exchangeable samples and a fixed clock. Coverage can "
                "change across studies or subgroups."
            )
            methods.append(note)
            body += "<p>" + escape(note) + "</p>"
        if name == "control_order" and table.order.ne("increasing").any():
            body += _warnings(
                [
                    "Age ordering failed or could not be checked in some controls. "
                    "Do not interpret their shifts as changes in age."
                ]
            )
        body += _table(table)
        if name == "samples":
            body += _sample_plot(table, folder, result.units)
        if name == "calibration":
            good = table.status.eq("supported")
            message = (
                f"{int(good.sum())} of {len(good)} controls could be calibrated out "
                "of sample. Contrasts stay on the native clock scale."
            )
            body += "<p>" + message + "</p>"
            methods.append("Control curves excluded each held group in turn. " + message)
        if name == "composition":
            methods.append(
                "Standardization used the mean reference sample fractions on types "
                "present in every subject in the stratum. Coverage is the retained "
                "reference fraction."
            )
        if name == "matched":
            methods.append(
                "Differences use independent sample means and Welch intervals. Unmatched "
                "strata and unreplicated comparisons are marked."
            )
    body += (
        "<p>Contrasts are descriptive. Review matching, calibration support and "
        "tissue composition before interpreting shifts.</p>"
    )
    (folder / "methods.md").write_text("\n\n".join(methods) + "\n", encoding="utf8")
    return _page(
        folder / "index.html",
        "Clock transfer",
        body,
        sorted(f.name for f in folder.iterdir() if f.is_file() and f.name != "index.html"),
    )
