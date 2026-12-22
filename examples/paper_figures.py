"""Build the notebook figures from completed runs. Reading scores never starts a fit."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

import clocksmith
from clocksmith.files import METRICS_FILE, PREPROCESSOR_FILE
from clocksmith.pipeline import evaluation_dir

BLUE = "#215382"
TEAL = "#16806f"
RUST = "#bb5f32"


def _save(fig, dest, name):
    dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest / f"{name}.png", dpi=175, bbox_inches="tight", facecolor="white")
    return fig


def _bar(ax, series, title, color=BLUE, limit=True, errors=None):
    y = np.arange(len(series))
    ax.barh(y, series.values, color=color, height=0.62, xerr=errors, capsize=3)
    ax.set_yticks(y, series.index)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", weight="bold", pad=14, fontsize=12)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dbe2e9")
    if limit:
        ax.set_xlim(0, 1.12)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
        for i, v in enumerate(series):
            err = errors[i] if errors is not None else 0
            ax.text(v + 0.012 + err, i, f"{v:.1%}", va="center", fontsize=9)


def _label(table):
    seeds = sorted(table.seed.unique())
    return f"seed {seeds[0]}" if len(seeds) == 1 else f"{len(seeds)} training seeds"


def _scores(table, names, metric="f1"):
    data = table[table.variant.isin(names)]
    missing = set(names) - set(data.variant)
    if missing:
        raise ValueError(f"Missing model results: {sorted(missing)}")
    if data.duplicated(["variant", "seed"]).any():
        raise ValueError("Duplicate model fit in this panel")
    if len({frozenset(d.seed) for _, d in data.groupby("variant")}) > 1:
        raise ValueError("Unequal seed coverage. Complete the panel before comparing models.")
    return data.groupby("variant")[metric].agg(["mean", "std", "size"]).loc[names]


def models(table: pd.DataFrame, folder: Path) -> plt.Figure:
    """Compare a predetermined model list without selecting on the test scores."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained")
    for ax, keys, title, color in [
        (axes[0], ["logistic", "forest", "xgboost", "mlp", "three-conv"], "Model family", BLUE),
        (
            axes[1],
            ["one-conv", "two-conv", "three-conv", "shuffle"],
            "Architecture and gene order",
            TEAL,
        ),
    ]:
        frame = _scores(table, keys, "accuracy")
        _bar(ax, frame["mean"], title, color, errors=frame["std"].fillna(0).to_numpy())
    fig.suptitle(
        f"TimeFlies · shared test cells · {_label(table)}",
        weight="bold",
    )
    return _save(fig, folder, "06-models")


def importance(run: str | Path) -> pd.Series:
    """Average absolute SHAP values equally over the model outputs."""
    return clocksmith.gene_importance(run)


def initial(table: pd.DataFrame, folder: Path) -> plt.Figure:
    """Cell-type scores and the leading genes from the reference clock."""
    ref = table[(table.variant == "three-conv") & (table.seed == 42)].iloc[0]
    groups = table[table.variant.str.startswith("joint-")].groupby("cell_type").f1.mean()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    _bar(axes[0], groups.sort_values(ascending=False), f"Macro F1 by cell type · {_label(table)}")
    _bar(axes[1], importance(ref.folder).head(10), "Mean absolute SHAP  ·  seed 42", TEAL, False)
    return _save(fig, folder, "01-clock")


def lnc(table: pd.DataFrame, folder: Path) -> plt.Figure:
    """Separate feature-filter comparisons from the top-100 lncRNA overlap."""
    scores = _scores(table, ["three-conv", "without-lnc", "lnc-only", "matched-non-lnc"])
    rows = {}
    for row in table[(table.seed == 42) & table.variant.str.startswith("joint-")].itertuples():
        ids = importance(row.folder).head(100).index
        rows[row.cell_type] = {gene for gene in ids if gene.startswith("lncRNA:")}
    shared = pd.DataFrame(
        {name: {k: len(v & other) for k, v in rows.items()} for name, other in rows.items()}
    )
    shared.to_csv(folder / "lnc-overlap.csv")
    genes = sorted(set().union(*rows.values()))
    membership = pd.DataFrame(
        {cell: [gene in names for gene in genes] for cell, names in rows.items()},
        index=pd.Index(genes, name="gene"),
    )
    membership["cell_types"] = membership.sum(axis=1)
    membership.sort_values("cell_types", ascending=False, kind="stable").to_csv(
        folder / "lnc-membership-seed42.csv"
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    _bar(
        axes[0],
        scores["mean"],
        f"Macro F1 by gene filter · {_label(table)}",
        BLUE,
        errors=scores["std"].fillna(0).to_numpy(),
    )
    _matrix(axes[1], shared, "Shared lncRNAs in top 100  ·  seed 42", "d")
    return _save(fig, folder, "02-lnc")


def _matrix(ax, data, title, fmt):
    ax.imshow(
        data.to_numpy(),
        cmap="Blues",
        aspect="auto",
        vmin=0,
        vmax=1 if fmt != "d" else max(data.max().max(), 1),
    )
    ax.set_xticks(range(len(data.columns)), data.columns, rotation=28, ha="right")
    ax.set_yticks(range(len(data.index)), data.index)
    ax.set_title(title, loc="left", weight="bold", pad=14, fontsize=12)
    for (i, j), value in np.ndenumerate(data.to_numpy()):
        high = value > (0.55 if fmt != "d" else 0.55 * data.max().max())
        ax.text(
            j,
            i,
            format(value, fmt) if np.isfinite(value) else "-",
            ha="center",
            va="center",
            color="white" if high else "#162334",
        )


def sex_comparisons(table: pd.DataFrame, folder: Path) -> plt.Figure:
    """Label training and evaluation sex explicitly to avoid transposed axes."""
    joint = table[(table.trained_on != "all") & (table.cell_type != "all")].copy()
    joint["direction"] = joint.trained_on + " → " + joint.scored_on
    matrix = joint.pivot_table(index="cell_type", columns="direction", values="f1", aggfunc="mean")
    matrix.to_csv(folder / "train-to-test-f1.csv")
    rows = []
    same = joint[(joint.trained_on == joint.scored_on) & (joint.seed == 42)]
    for label, group in same.groupby("cell_type"):
        lookup = dict(zip(group.trained_on, group.folder, strict=True))
        if set(lookup) != {"male", "female"}:
            raise ValueError(f"Missing a sex for {label}")
        comparison = clocksmith.compare_rankings(lookup, top=100)
        for sex, run in lookup.items():
            comparison[sex + "_top5"] = " | ".join(importance(run).head(5).index)
        rows.append(comparison.assign(cell_type=label))
    pairs = pd.concat(rows).set_index("cell_type")
    pairs.to_csv(folder / "sex-rankings.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
    _bar(axes[0], pairs.overlap, "Shared genes in top 100  ·  seed 42", TEAL, False)
    _matrix(axes[1], matrix, f"Macro F1 · training → test · {_label(table)}", ".1%")
    return _save(fig, folder, "03-sex")


def confusions(table: pd.DataFrame, folder: Path, seed: int = 42) -> plt.Figure:
    """Compare both training sexes on each test sex, with a shared color scale."""
    matched = table[(table.seed == seed) & (table.trained_on != "all") & (table.cell_type != "all")]
    results = matched.set_index(["cell_type", "trained_on", "scored_on"], verify_integrity=True)
    types = sorted(matched.cell_type.unique())
    directions = [(a, b) for b in ("female", "male") for a in ("female", "male")]
    if not types or len(results) != len(types) * len(directions):
        raise ValueError(f"Incomplete sex comparison for seed {seed}")
    fig, axes = plt.subplots(
        len(types), 4, figsize=(12, 2.25 * len(types) + 1), squeeze=False, layout="constrained"
    )
    counts = {}
    for i, tissue in enumerate(types):
        for j, (train, test) in enumerate(directions):
            key = (tissue, train, test)
            run = Path(results.loc[key, "folder"])
            dest = run if train == test else evaluation_dir(run, sex=test)
            labels = json.loads((run / PREPROCESSOR_FILE).read_text(encoding="utf8"))["classes"]
            metrics = json.loads((dest / METRICS_FILE).read_text(encoding="utf8"))
            data = pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels)
            counts[key] = data
            rates = data.div(data.sum(axis=1).replace(0, np.nan), axis=0)
            ax = axes[i, j]
            _matrix(ax, rates, f"{train} → {test}" if i == 0 else "", ".0%")
            if j == 0:
                ax.set_ylabel(tissue, weight="bold")
    pd.concat(counts, names=["cell_type", "training", "test", "true_age"]).to_csv(
        folder / f"confusion-counts-seed{seed}.csv"
    )
    fig.suptitle(f"Training → test sex · share of each observed age · seed {seed}", weight="bold")
    fig.supxlabel("Predicted age (days)")
    fig.supylabel("Observed age (days)")
    return _save(fig, folder, f"confusion-seed{seed}")


def disease(table: pd.DataFrame, screen: pd.DataFrame, folder: Path) -> plt.Figure:
    """Compare only matched sex and tissue, with an explicit common-gene universe."""
    rows = []
    same = table[(table.seed == 42) & (table.trained_on == table.scored_on)]
    for (cell, sex, age, group), sub in screen.groupby(
        ["cell_type", "sex", "age", "group"], observed=True
    ):
        candidates = same[(same.trained_on == sex) & (same.cell_type == cell)]
        if len(candidates) != 1:
            raise ValueError(f"Expected one seed-42 {sex} clock for {cell}")
        scores = importance(candidates.folder.iloc[0])
        tested = set(sub.loc[sub.q.notna(), "gene"]) & set(scores.index)
        if len(tested) < 100:
            raise ValueError("Too few joint genes for top-100 comparison")
        leading = set(scores[scores.index.isin(tested)].head(100).index)
        hits = set(sub.loc[sub.q < 0.05, "gene"]) & tested
        summary = clocksmith.gene_overlap(leading, hits, universe=tested)
        rows.append({"cell_type": cell, "sex": sex, "age": age, "group": group, **summary})
    out = pd.DataFrame(rows)
    out.to_csv(folder / "descriptive-de-overlap.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 6.3), layout="constrained")
    labels = [f"{r.group}   {r.sex}   {r.age}d   {r.cell_type}" for r in out.itertuples()]
    _bar(
        ax,
        pd.Series(out.overlap.to_numpy(), index=labels),
        "Historical cell-level screen  ·  descriptive only",
        BLUE,
        False,
    )
    ax.scatter(
        out.expected, range(len(out)), color=RUST, s=25, zorder=4, label="Expected by chance"
    )
    ax.set_xlabel("Genes among the top 100 also called by Wilcoxon (adjusted p < 0.05)")
    ax.legend(loc="lower right")
    return _save(fig, folder, "04-descriptive")


def corrected(raw: Path, corrected_folder: Path) -> pd.DataFrame:
    """Check matching held-out barcodes before comparing raw counts with scVI."""
    saved = json.loads((raw / "accuracy.json").read_text(encoding="utf8"))
    baseline = next(row for row in saved["runs"] if row["seed"] == 42)
    if set(json.loads((raw / "split.json").read_text())["held_out"]) != set(
        json.loads((corrected_folder / "split.json").read_text())["held_out"]
    ):
        raise ValueError("Holdout mismatch. No paired comparison is possible.")
    rows = []
    corrected_runs = list(corrected_folder.glob("*/metrics.json"))
    if len(corrected_runs) != 1:
        raise ValueError("Expected one corrected run in a separate output folder")
    for label, path in [
        ("raw", raw / baseline["run"] / "metrics.json"),
        ("scVI", corrected_runs[0]),
    ]:
        metrics = json.loads(path.read_text(encoding="utf8"))
        rows.append(
            {
                "input": label,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["f1"],
                "n_test": metrics["n_cells"],
            }
        )
    return pd.DataFrame(rows)


def directions(
    table: pd.DataFrame,
    screen: pd.DataFrame,
    folder: Path,
    *,
    top: int = 50,
    cutoff: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Revisit the Figure 4 design by sex and neuron type, keeping each named gene.

    This historical Wilcoxon screen describes cells. It cannot estimate
    between-animal variance with one sample per genotype.
    """
    same = table[(table.seed == seed) & (table.trained_on == table.scored_on)]
    ages = pd.to_numeric(screen.age, errors="raise")
    rows = []
    for cell in ("CNS neuron", "sensory neuron"):
        for sex in ("female", "male"):
            runs = same[(same.trained_on == sex) & (same.cell_type == cell)]
            if len(runs) != 1:
                raise ValueError(f"Expected one seed-{seed} {sex} clock for {cell}")
            scores = importance(runs.folder.iloc[0])
            for genotype, age in (("AB42", 20), ("hTau", 30)):
                subset = screen.loc[
                    (ages == age)
                    & (screen.sex == sex)
                    & (screen.cell_type == cell)
                    & (screen.group == genotype)
                ]
                if subset.empty or not subset.reference.eq("control").all():
                    raise ValueError(f"Missing controls for {genotype} {age} {sex} {cell}")
                overlap = clocksmith.directional_overlap(scores, subset, top=top, cutoff=cutoff)
                rows.append(
                    overlap.assign(
                        sex=sex,
                        cell_type=cell,
                        age=age,
                        group=genotype,
                        seed=seed,
                        inference="descriptive cell-level screen",
                    )
                )
    combined = pd.concat(rows, ignore_index=True)
    prefix = f"directional-top{top}-seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    combined.to_csv(folder / f"{prefix}.csv", index=False)
    counts = combined.pivot_table(
        index=["group", "age", "sex", "cell_type"],
        columns="direction",
        values="rank",
        aggfunc="size",
        fill_value=0,
    )
    counts.to_csv(folder / f"{prefix}-counts.csv")
    show = counts.reindex(columns=["down", "up"], fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    positions = np.arange(len(show))
    lower = ax.barh(positions, -show.down, color=RUST, label="Lower in disease model")
    higher = ax.barh(positions, show.up, color=BLUE, label="Higher in disease model")
    ax.bar_label(lower, labels=[str(n) if n else "" for n in show.down], padding=4)
    ax.bar_label(higher, labels=[str(n) if n else "" for n in show.up], padding=4)
    bound = max(float(show.to_numpy().max()), 1.0) * 1.14
    ax.set_xlim(-bound, bound)
    ax.axvline(0, color="#555", linewidth=0.8)
    ax.set_yticks(
        positions,
        [f"{'Aβ42' if g == 'AB42' else g} · {a}d · {s} · {t}" for g, a, s, t in show.index],
    )
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.xaxis.set_major_formatter(lambda x, _: f"{abs(x):g}")
    ax.set_xlabel(f"Top {top} clock genes with adjusted p < {cutoff:g} · descriptive only")
    ax.set_title(f"Direction of expression change relative to controls · seed {seed}")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False)
    ax.spines[["right", "top"]].set_visible(False)
    _save(fig, folder, prefix)
    plt.close(fig)
    return combined
