"""Offline gene review, with separate files for the sample-level audit."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd

from ..._version import __version__
from ..replication import GeneReplication
from ..trajectory import AgeTrajectory
from . import common


def _study_tables(study: AgeTrajectory, genes: pd.Index) -> dict[str, pd.DataFrame]:
    measured = genes.intersection(study.genes.index)
    return {
        "samples": study.samples.reset_index(),
        "mapping": study.mapping.reset_index(),
        "trends": study.genes.loc[measured].reset_index(),
        **(
            {"influence": study.leave_one_out(measured.tolist()).T.reset_index()}
            if len(measured)
            else {}
        ),
        "means": study.means[measured].T.reset_index(),
        "expression": study.expression[measured].T.reset_index(),
    }


def _series(study: AgeTrajectory, genes: pd.Index) -> dict[str, Any]:
    # The standalone chart never needs the individual sample identifiers.
    measured = genes.intersection(study.genes.index)
    values = study.expression[measured].sort_index()
    return {
        "ages": study.samples.loc[values.index, "age"].tolist(),
        "values": values.round(8).to_dict(orient="list"),
        "effects": study.genes.loc[measured, "effect"].to_dict(),
    }


def _chart(result: GeneReplication, genes: pd.Index) -> str:
    payload = {
        "source": _series(result.source, genes),
        "target": _series(result.target, genes),
        "units": result.source.units,
    }
    data = json.dumps(payload, allow_nan=False).replace("<", r"\u003c")
    js = Path(__file__).with_name("trajectory.js").read_text(encoding="utf8")
    names = result.source.mapping
    aliases = dict(zip(names.gene, names.index, strict=True))
    choices = []
    for gene in genes:
        name = aliases.get(gene, gene) if gene in result.source.genes.index else gene
        if name == gene:
            choices.append(f"<option>{escape(gene)}</option>")
        else:
            label = escape(f"{name} · {gene}")
            choices.append(f'<option value="{escape(gene)}">{label}</option>')
    options = "".join(choices)
    return f"""
    <h2>Explore the age windows</h2>
    <label>Gene
    <select id="gene" style="max-width:100%;font:inherit;padding:5px">{options}</select></label>
    <div id="plot" style="display:flex;flex-wrap:wrap;gap:12px" aria-live="polite"></div>
    <p>Each point is one sample. Lines join age means. Vertical scales show
    log₂(1 + counts per million) and can differ between cohorts. Check for
    reversals before summarizing a gene by its two endpoints.</p>
    <script type="application/json" id="profiles">{data}</script><script>{js}</script>
    """


def _overview(result: GeneReplication) -> str:
    def window(study: AgeTrajectory) -> str:
        lo, hi = study.means.index[[0, -1]]
        return f"{lo:g} to {hi:g} {escape(study.units)}"

    rows = []
    for _, row in result.summary.iterrows():
        value = f"{row.agreement_points:g} of {row.selected} points"
        rate = f"{row.agreement:.1%} among measured" if row.measured else "No agreement estimate"
        note = f"{row.measured}/{row.selected} measured"
        if not row.coverage_ok:
            note += " · low coverage"
        signed = f"{row.signed_rho:+.3f}" if row.series_measured else "—"
        score = row.agreement_points / row.selected
        rows.append(
            f'<section class="panel"><strong>{escape(row.panel)}</strong>'
            f'<span>{value}</span><i style="--share:{score:.4%}"></i>'
            f"<small>{note} · {rate}</small>"
            f"<small>{row.agree} agree · {row.oppose} oppose · {row.ties} tied</small>"
            f"<small>Signed rho {signed} ({row.series_measured} genes)</small></section>"
        )
    return """
    <style>
    .panel{display:grid;grid-template-columns:1fr auto;gap:.3em .9em;padding:.9em 0;
           font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
    .panel span{font-weight:650}
    .panel i{display:block;height:9px;grid-column:1/-1;
        background:linear-gradient(to right,#13776a var(--share),#dae3dc var(--share))}
    .panel small{color:#465855}
    @media(max-width:700px){.panel small{grid-column:1/-1}}
    </style>""" + (
        f"<p>Source {window(result.source)} · Target {window(result.target)}</p>" + "".join(rows)
    )


def write_replication(result: GeneReplication, path: Path) -> Path:
    """Write the result with literal gene names, study settings and exclusions."""
    path.mkdir(parents=True, exist_ok=True)
    genes = pd.Index(result.genes.gene.unique())
    tables = {
        "summary": result.summary,
        "genes": result.genes,
        "omissions": result.omissions,
    }
    if result.rankings:
        tables["stability"] = result.rankings.stability
        tables["comparison"] = result.rankings.comparison
    manifest: dict[str, Any] = {
        "version": __version__,
        "min_coverage": result.min_coverage,
        "warnings": result.warnings,
        "panels": result.genes.groupby("panel", sort=False).gene.agg(list).to_dict(),
    }
    design = []
    for name, study in (("source", result.source), ("target", result.target)):
        manifest[name] = study.settings
        for label, frame in _study_tables(study, genes).items():
            tables[f"{name}_{label}"] = frame
        for age, count in study.samples.age.value_counts().sort_index().items():
            design.append({"study": name, "age": age, "units": study.units, "samples": count})
    links = ["study.json"]
    (path / links[0]).write_text(
        json.dumps(manifest, indent=2, default=str, allow_nan=False), encoding="utf8"
    )
    for stem, table in tables.items():
        links.append(stem + ".csv")
        table.to_csv(path / links[-1], index=False)
    body = (
        "<p>Do genes that change with age in the source move in the same direction in "
        "the target? These comparisons describe gene trends. They do not measure "
        "prediction accuracy or identify causes of aging.</p>"
        + common.warnings(list(result.warnings))
        + "<h2>Fixed gene panels</h2>"
        + _overview(result)
        + "<p>Each match earns one point and a tie earns half. The bar shows points out of "
        "all selected genes. The percentage uses only genes measured in both studies. "
        "Unmeasured genes earn no points and do not count as opposing changes. "
        f"Minimum endpoint coverage {result.min_coverage:.0%}.</p>"
        "<p>Signed rho averages correlation with "
        "age across all target age means, oriented by the source endpoint change. "
        "The series can include genes seen only at intermediate target ages.</p>"
        + (
            "<p>With two target ages, signed rho adds no evidence about the trajectory.</p>"
            if len(result.target.means) == 2
            else ""
        )
        + _chart(result, genes)
        + "<h2>Samples at each age</h2>"
        + common.table(pd.DataFrame(design))
        + "<h2>Sensitivity to a single sample</h2>"
        "<p>See the influence files for the change per gene after individual samples are "
        "omitted. An extreme value can alter the size of a change even if its sign holds.</p>"
        "<p>Largest changes in agreement when leaving out one endpoint sample. A blank "
        "estimate means the remaining samples cannot support the same contrast. "
        "The CSV includes sample IDs. Check before sharing.</p>"
    )
    if not result.omissions.empty:
        rows = result.omissions.drop(columns="sample").sort_values(
            "delta", key=lambda x: x.abs(), ascending=False
        )
        body += common.table(rows, limit=10)
    else:
        body += "<p>No jointly measured endpoint genes.</p>"
    if result.rankings:
        body += "<h2>Gene selection in the source</h2>" + common.table(
            result.rankings.comparison[["left", "right", "universe", "spearman", "overlap"]]
        )
    return common.page(path / "index.html", "Gene replication", body, links)
