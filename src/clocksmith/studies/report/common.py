"""HTML, plots and version information shared by study reports."""

from __future__ import annotations

import base64
import platform
from html import escape
from importlib import metadata
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from ..._version import __version__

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


def table(frame: pd.DataFrame, limit: int = 30) -> str:
    """Render a preview and point readers to the full table when truncated."""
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


def page(path: Path, title: str, body: str, links: list[str]) -> Path:
    """Write a standalone report with links to the files alongside it."""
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


def warnings(items: list[str]) -> str:
    """Render study warnings only when there are findings to display."""
    if not items:
        return ""
    return "<aside>" + "".join(f"<p>{escape(x)}</p>" for x in items) + "</aside>"


def _figure(fig: Figure, folder: Path, name: str, alt: str) -> str:
    fig.savefig(folder / (name + ".svg"), format="svg", bbox_inches="tight")
    png = folder / (name + ".png")
    fig.savefig(png, dpi=180, bbox_inches="tight")
    image = base64.b64encode(png.read_bytes()).decode()
    return f'<img alt="{escape(alt)}" src="data:image/png;base64,{image}">'


def age_bias(units: pd.DataFrame, units_name: str) -> str:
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


def sample_plot(units: pd.DataFrame, folder: Path, units_name: str) -> str:
    """Plot the age estimate or classification accuracy for each sample."""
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


def versions() -> dict[str, str]:
    """Record the runtime and installed modelling libraries."""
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
