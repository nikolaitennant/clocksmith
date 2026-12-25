"""Figures written alongside a run's results."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import roc_curve

# Figures are built on Figure objects directly, not through pyplot, so
# importing this module never touches the global matplotlib state or backend.


def _save(figure: Figure, path: Path) -> Path:
    figure.savefig(path, dpi=200, bbox_inches="tight")
    return path


def training_curves(metrics: dict[str, list[float]], best_epoch: int, path: Path) -> Path:
    """Training and validation curves, one panel per metric."""
    names = [name for name in metrics if not name.startswith("val_")]
    figure = Figure(figsize=(5 * len(names), 4))
    epochs = np.arange(1, len(metrics[names[0]]) + 1)
    for axis, name in zip(np.atleast_1d(figure.subplots(1, len(names))), names, strict=True):
        axis.plot(epochs, metrics[name], label="training")
        axis.plot(epochs, metrics[f"val_{name}"], label="validation")
        axis.axvline(best_epoch, color="0.6", linestyle="--", linewidth=1, label="best epoch")
        axis.set(xlabel="epoch", ylabel=name)
        axis.legend(frameon=False)
    return _save(figure, path)


def confusion_matrix(matrix: list[list[int]], classes: tuple[str, ...], path: Path) -> Path:
    """Row-normalised confusion matrix with counts in each cell."""
    counts = np.asarray(matrix)
    fractions = counts / counts.sum(axis=1, keepdims=True).clip(min=1)

    figure = Figure(figsize=(1.1 * len(classes) + 2, 1.1 * len(classes) + 1.5))
    axis = figure.subplots()
    image = axis.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
    for row in range(len(classes)):
        for column in range(len(classes)):
            axis.text(
                column,
                row,
                f"{counts[row, column]:,}",
                ha="center",
                va="center",
                color="white" if fractions[row, column] > 0.5 else "black",
            )
    ticks = np.arange(len(classes))
    axis.set(
        xticks=ticks,
        yticks=ticks,
        xticklabels=classes,
        yticklabels=classes,
        xlabel="predicted",
        ylabel="true",
    )
    figure.colorbar(image, ax=axis, label="fraction of true class", fraction=0.046)
    return _save(figure, path)


def roc_curves(
    y_true: np.ndarray, probabilities: np.ndarray, classes: tuple[str, ...], path: Path
) -> Path:
    """One-vs-rest ROC curve for every class that has cells."""
    figure = Figure(figsize=(5, 5))
    axis = figure.subplots()
    for index, name in enumerate(classes):
        is_class = y_true == index
        if is_class.all() or not is_class.any():
            continue
        false_positive, true_positive, _ = roc_curve(is_class, probabilities[:, index])
        axis.plot(false_positive, true_positive, label=name)
    axis.plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1)
    axis.set(xlabel="false positive rate", ylabel="true positive rate", aspect="equal")
    axis.legend(title="class", frameon=False)
    return _save(figure, path)


def predicted_vs_true(y_true: np.ndarray, y_pred: np.ndarray, target: str, path: Path) -> Path:
    """Scatter of regression predictions against the truth."""
    figure = Figure(figsize=(5, 5))
    axis = figure.subplots()
    axis.scatter(y_true, y_pred, s=4, alpha=0.3, linewidths=0)
    low, high = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    axis.plot([low, high], [low, high], color="0.6", linestyle="--", linewidth=1)
    axis.set(xlabel=f"true {target}", ylabel=f"predicted {target}")
    return _save(figure, path)


def gene_importance(importance: pd.DataFrame, path: Path, top: int = 20) -> Path:
    """Stacked bars of mean |SHAP| for the ``top`` genes, split by output."""
    shown = importance.head(top).iloc[::-1]
    figure = Figure(figsize=(6, 0.3 * len(shown) + 1.5))
    axis = figure.subplots()
    left = np.zeros(len(shown))
    for output in shown.columns:
        axis.barh(shown.index, shown[output], left=left, label=str(output))
        left += shown[output].to_numpy()
    axis.set(xlabel="mean |SHAP value|")
    if len(shown.columns) > 1:
        axis.legend(title="output", frameon=False)
    return _save(figure, path)


def expected_by_true(
    table: pd.DataFrame, target: str, classes: tuple[str, ...], path: Path
) -> Path:
    """Predicted age (the probability-weighted class) for the cells of each true age."""
    truth = table[target].astype(str)
    values = [table.loc[truth == label, f"expected_{target}"].to_numpy() for label in classes]
    positions = [float(label) for label in classes]
    width = 0.6 * min(np.diff(positions), default=10.0)

    figure = Figure(figsize=(6, 4.5))
    axis = figure.subplots()
    shown = [(v, p) for v, p in zip(values, positions, strict=True) if len(v)]
    axis.violinplot(
        [v for v, _ in shown], positions=[p for _, p in shown], widths=width, showmedians=True
    )
    span = [min(positions), max(positions)]
    axis.plot(span, span, color="0.5", linestyle="--", linewidth=1, label="predicted = true")
    axis.set(xlabel=f"true {target}", ylabel=f"predicted {target}", xticks=positions)
    axis.set_xticklabels(classes)
    axis.legend(frameon=False)
    return _save(figure, path)


def group_scores(table: pd.DataFrame, column: str, metric: str, path: Path) -> Path:
    """One bar per value of ``column``, with the number of cells it was scored on."""
    rows = table[table["column"] == column].sort_values(metric)
    figure = Figure(figsize=(6, 0.35 * len(rows) + 1.5))
    axis = figure.subplots()
    axis.barh(rows["group"].astype(str), rows[metric], color="#4c72b0")
    for y, (value, n) in enumerate(zip(rows[metric], rows["n_cells"], strict=True)):
        axis.text(value, y, f"  {value:.3f}  (n={n:,})", va="center", fontsize=8)
    axis.set(xlabel=metric, title=f"{metric} by {column}", xlim=(0, 1.15 * rows[metric].max()))
    return _save(figure, path)


def shap_summary(
    values: np.ndarray,
    expression: np.ndarray,
    genes: list[str],
    title: str,
    path: Path,
    top: int = 15,
) -> Path:
    """Each cell's SHAP value for the most important genes, coloured by expression.

    ``values`` and ``expression`` have one row per explained cell and one
    column per gene.
    """
    order = np.argsort(np.abs(values).mean(axis=0))[::-1][:top][::-1]
    rng = np.random.default_rng(0)
    figure = Figure(figsize=(6.5, 0.32 * len(order) + 1.5))
    axis = figure.subplots()
    for y, column in enumerate(order):
        level = expression[:, column]
        span = np.ptp(level) or 1.0
        points = axis.scatter(
            values[:, column],
            y + rng.uniform(-0.25, 0.25, len(level)),
            c=(level - level.min()) / span,
            cmap="coolwarm",
            s=6,
            linewidths=0,
            vmin=0,
            vmax=1,
        )
    axis.axvline(0, color="0.6", linewidth=1)
    axis.set(yticks=range(len(order)), xlabel="SHAP value (effect on this class)", title=title)
    axis.set_yticklabels([genes[c] for c in order])
    figure.colorbar(points, ax=axis, label="expression (low to high)", ticks=[])
    return _save(figure, path)
