"""Exploratory summary of a dataset before any model is trained."""

from __future__ import annotations

import base64
import html
import json
import logging
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.figure import Figure

from .config import Config
from .data import io
from .data.prepare import filter_cells
from .utils.sorting import natural_key

logger = logging.getLogger(__name__)

MAX_LEVELS = 50
PCA_CELLS = 20_000


def confounders(obs: pd.DataFrame, target: str) -> pd.DataFrame:
    """Find categorical columns that give away the target on their own.

    If every cell of one age was sequenced in its own batch, a model can
    recognise that age from the batch, and the data alone cannot tell a
    technical difference from a biological one.

    Parameters
    ----------
    obs
        Cell metadata.
    target
        The column being predicted.

    Returns
    -------
    pandas.DataFrame
        One row per categorical column with at most 50 levels, sorted by
        ``purity``: the accuracy of predicting the target from that column
        alone. ``isolates`` lists the target values that share none of the
        column's levels with any other target value, so the column identifies
        them perfectly.
    """
    labels = obs[target].astype(str)
    rows = []
    for column in obs.columns:
        values = obs[column]
        is_categorical = isinstance(values.dtype, pd.CategoricalDtype) or values.dtype == object
        if column == target or not is_categorical or not 1 < values.nunique() <= MAX_LEVELS:
            continue
        present = pd.crosstab(values.astype(str), labels) > 0
        shared = present.sum(axis=1) > 1
        isolated = [name for name in present.columns if not (present[name] & shared).any()]
        isolated.sort(key=natural_key)
        counts = pd.crosstab(values.astype(str), labels)
        rows.append(
            {
                "column": column,
                "levels": len(counts),
                "purity": float(counts.max(axis=1).sum() / counts.to_numpy().sum()),
                "isolates": ", ".join(isolated),
            }
        )
    frame = pd.DataFrame(rows, columns=["column", "levels", "purity", "isolates"])
    return frame.sort_values("purity", ascending=False).set_index("column")


def _per_cell(adata: ad.AnnData) -> pd.DataFrame:
    x = adata.X
    counts = np.asarray(x.sum(axis=1)).ravel()
    detected = np.asarray((x > 0).sum(axis=1)).ravel()
    return pd.DataFrame({"total_counts": counts, "genes_detected": detected}, index=adata.obs_names)


def _top_genes(adata: ad.AnnData, n: int = 20) -> pd.Series:
    mean = np.asarray(adata.X.mean(axis=0)).ravel()
    order = np.argsort(mean)[::-1][:n]
    return pd.Series(mean[order], index=adata.var_names[order], name="mean_expression")


def _class_counts_figure(obs: pd.DataFrame, target: str, by: str | None) -> Figure:
    figure = Figure(figsize=(6, 4))
    axis = figure.subplots()
    if by is None:
        obs[target].astype(str).value_counts().sort_index().plot.bar(ax=axis, color="0.4")
    else:
        pd.crosstab(obs[target].astype(str), obs[by].astype(str)).plot.bar(ax=axis, stacked=True)
        axis.legend(title=by, frameon=False)
    axis.set(xlabel=target, ylabel="cells")
    return figure


def _depth_figure(per_cell: pd.DataFrame, labels: pd.Series) -> Figure:
    figure = Figure(figsize=(9, 4))
    groups = sorted(labels.unique(), key=natural_key)
    for axis, column in zip(figure.subplots(1, 2), per_cell.columns, strict=True):
        axis.boxplot(
            [per_cell.loc[(labels == group).to_numpy(), column] for group in groups],
            tick_labels=groups,
            showfliers=False,
        )
        axis.set(xlabel=labels.name, ylabel=column.replace("_", " "), yscale="log")
    return figure


def _embedded(adata: ad.AnnData, target: str, seed: int) -> ad.AnnData:
    """Return a subsample, normalised and log-transformed, with PCA and UMAP coordinates."""
    if adata.n_obs > PCA_CELLS:
        rows = np.sort(np.random.default_rng(seed).choice(adata.n_obs, PCA_CELLS, replace=False))
        adata = adata[rows]
    # normalize_total works in place, so it gets its own float copy.
    x: Any = adata.X.astype(np.float32)
    scratch = ad.AnnData(x, obs=adata.obs[[target]].copy(), var=pd.DataFrame(index=adata.var_names))
    sc.pp.normalize_total(scratch, target_sum=1e4)
    sc.pp.log1p(scratch)
    n_comps = max(2, min(30, scratch.n_obs - 1, scratch.n_vars - 1))
    sc.pp.pca(scratch, n_comps=n_comps, random_state=seed)
    sc.pp.neighbors(scratch, n_neighbors=min(15, scratch.n_obs - 1), random_state=seed)
    sc.tl.umap(scratch, random_state=seed)
    return scratch


def _scatter_figure(scratch: ad.AnnData, target: str, key: str, axes: tuple[str, str]) -> Figure:
    figure = Figure(figsize=(5.5, 5))
    axis = figure.subplots()
    labels = scratch.obs[target].astype(str)
    for group in sorted(labels.unique(), key=natural_key):
        points = scratch.obsm[key][(labels == group).to_numpy()]
        axis.scatter(points[:, 0], points[:, 1], s=3, alpha=0.4, linewidths=0, label=group)
    axis.set(xlabel=axes[0], ylabel=axes[1])
    axis.legend(title=target, frameon=False, markerscale=4)
    return figure


def _correlation_figure(scratch: ad.AnnData, n_genes: int = 30) -> Figure:
    """Correlation between the most variable genes, after normalisation and log."""
    matrix: Any = scratch.X
    x = np.asarray(matrix.toarray() if hasattr(matrix, "toarray") else matrix)
    top = np.argsort(x.var(axis=0))[::-1][:n_genes]
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = np.nan_to_num(np.corrcoef(x[:, top], rowvar=False))
    names = scratch.var_names[top]
    figure = Figure(figsize=(0.28 * len(top) + 2.5, 0.28 * len(top) + 1.5))
    axis = figure.subplots()
    image = axis.imshow(correlation, cmap="RdBu_r", vmin=-1, vmax=1)
    axis.set_xticks(range(len(top)), names, rotation=90, fontsize=7)
    axis.set_yticks(range(len(top)), names, fontsize=7)
    axis.set_title(f"Correlation of the {len(top)} most variable genes")
    figure.colorbar(image, ax=axis, shrink=0.7)
    return figure


def _report(
    title: str, summary: dict[str, Any], tables: dict[str, pd.DataFrame], figures: dict[str, Path]
) -> str:
    parts = [
        "<!doctype html><meta charset='utf-8'>",
        f"<title>{html.escape(title)}</title>",
        "<style>body{font:15px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;"
        "padding:0 1rem}table{border-collapse:collapse}td,th{padding:.2rem .7rem;"
        "border-bottom:1px solid #ddd;text-align:right}img{max-width:100%}"
        ".warn{background:#fff3cd;padding:.6rem 1rem;border-radius:.3rem}</style>",
        f"<h1>{html.escape(title)}</h1>",
        f"<p>{summary['n_cells']:,} cells &times; {summary['n_genes']:,} genes after the "
        "cell filters in the config.</p>",
    ]
    parts += [f"<p class='warn'>{html.escape(warning)}</p>" for warning in summary["warnings"]]
    for heading, table in tables.items():
        parts += [f"<h2>{html.escape(heading)}</h2>", table.to_html(float_format="{:.3g}".format)]
    for heading, path in figures.items():
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        parts += [
            f"<h2>{html.escape(heading)}</h2>",
            f"<img src='data:image/png;base64,{encoded}'>",
        ]
    return "\n".join(parts)


def run(config: Config, adata: ad.AnnData | None = None) -> Path:
    """Summarise a dataset before any model is trained on it.

    The cell filters in the config are applied first, so the report describes
    the cells a model would actually be trained on.

    Parameters
    ----------
    config
        Names the dataset, the target and the cell filters.
    adata
        Cells already in memory, used instead of reading ``data.file``.

    Returns
    -------
    Path
        The output folder, ``eda/`` in the dataset's results folder, holding
        ``summary.json``, ``confounders.csv``, the figures and a self-contained
        ``report.html``.
    """
    cells = filter_cells(io.load(config, adata), config, "train")
    target = config.data.target
    labels = cells.obs[target].astype(str)

    out_dir = io.dataset_dir(config) / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_cell = _per_cell(cells)
    confounding = confounders(cells.obs, target)
    warnings = [
        f"'{column}' identifies {target} {isolated} exactly: those cells share no "
        f"'{column}' value with any other {target}. Unless '{column}' is itself derived "
        f"from {target}, a model can recognise them from technical differences between "
        f"'{column}' groups, which this dataset cannot tell apart from a real signal."
        for column, isolated in confounding["isolates"].items()
        if isolated
    ]
    for warning in warnings:
        logger.warning(warning)

    summary: dict[str, Any] = {
        "dataset": io.dataset_name(config),
        "n_cells": cells.n_obs,
        "n_genes": cells.n_vars,
        "class_counts": labels.value_counts().sort_index().to_dict(),
        "median_total_counts": float(per_cell["total_counts"].median()),
        "median_genes_detected": float(per_cell["genes_detected"].median()),
        "warnings": warnings,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    confounding.to_csv(out_dir / "confounders.csv")

    by = "sex" if "sex" in cells.obs and target != "sex" else None
    figures = {
        "Cells per class": (_class_counts_figure(cells.obs, target, by), "class_counts.png"),
        "Sequencing depth by class": (_depth_figure(per_cell, labels), "depth.png"),
    }
    scratch = _embedded(cells, target, config.seed)
    figures |= {
        "Principal components": (
            _scatter_figure(scratch, target, "X_pca", ("PC 1", "PC 2")),
            "pca.png",
        ),
        "UMAP": (_scatter_figure(scratch, target, "X_umap", ("UMAP 1", "UMAP 2")), "umap.png"),
        "Most variable genes": (_correlation_figure(scratch), "gene_correlation.png"),
    }
    saved = {}
    for heading, (figure, name) in figures.items():
        figure.savefig(out_dir / name, dpi=150, bbox_inches="tight")
        saved[heading] = out_dir / name

    depth = per_cell.groupby(labels.to_numpy()).median()
    depth.index.name = target
    tables = {
        f"Columns that predict {target} on their own": confounding,
        "Median depth per class": depth,
        "Most expressed genes": _top_genes(cells).to_frame(),
    }
    title = f"{io.dataset_name(config)}: {cells.n_obs:,} cells"
    (out_dir / "report.html").write_text(_report(title, summary, tables, saved), encoding="utf-8")
    return out_dir
