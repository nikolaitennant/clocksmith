"""Side-by-side scores for a fixed set of recipes."""

from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

import pandas as pd

from .common import page, table, warnings

if TYPE_CHECKING:
    from ..recipes import RecipeComparison


def write_comparison(result: RecipeComparison) -> None:
    """Show scores in design order and link to the individual study reports."""
    root, scores = result.output, result.scores
    scores.to_csv(root / "scores.csv")
    first = next(iter(result.benchmarks.values())).plan
    if first.task == "regression":
        metric = f"Mean absolute error in {escape(first.study.units)}"
        reading = (
            "We average predictions within each sample before measuring the error. "
            "Lower scores are better. A negative difference means smaller errors."
        )
    else:
        metric = "Accuracy per sample"
        reading = (
            "We average the fraction of correct predictions across samples. "
            "Higher scores are better. A positive difference means higher accuracy."
        )
    # Controls use the same original profiles and folds for every recipe.
    score = scores.metric.iloc[0]
    controls = pd.read_csv(first.output / "controls.csv", usecols=["control", score])
    depth = controls.loc[controls.control.eq("depth"), score].mean()
    depth_label = "profile totals" if first.study.recipe == "manual" else "sequencing depth"
    differences = scores[["delta", "lower", "upper", "wins", "ties", "losses"]].iloc[1:]
    links = " · ".join(
        f'<a href="{b.plan.output.name}/index.html">{escape(name)}</a>'
        for name, b in result.benchmarks.items()
    )
    body = (
        f"<p>{int(scores.samples.iloc[0])} samples · {len(first.folds)} folds · "
        f"seeds {', '.join(map(str, first.seeds))}</p>"
        "<p>Each recipe uses the same held-out samples. Every sample counts equally.</p>"
        + warnings(list(first.study.check.warnings))
        + f"<h2>{metric}</h2><p>{reading}</p>"
        + table(result.grid.rename_axis(columns=None).reset_index())
        + f"<p>Using {depth_label} alone gives a score of {depth:.4f} "
        "on the same samples. Check whether the clock adds information beyond "
        '<a href="recipe-1/controls.csv">simple controls</a>.</p>'
        + f"<h2>Differences from {escape(scores.reference.iloc[0])}</h2>"
        "<p>Delta is the recipe score minus the reference score. Wins count samples "
        "where the recipe did better. The 95% intervals resample paired samples, "
        "assuming they are independent and keeping the fitted clocks fixed.</p>"
        + table(differences.reset_index())
        + "<p>If you choose a recipe using these results, test it on fresh samples.</p>"
        f"<h2>Individual reports</h2><p>{links}</p>"
    )
    page(root / "index.html", "Compare recipes", body, ["scores.csv", "comparison.json"])
