"""Choose genes in a source study and score unchanged panels in another study."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..errors import DataError
from ..genes import compare_rankings, gene_importance, ranking_stability
from .trajectory import AgeTrajectory

Ranking = str | Path | pd.Series | pd.DataFrame


@dataclass(frozen=True)
class RankedPanels:
    """Lists selected in the source study, with per-fit stability and pairwise overlap."""

    panels: dict[str, list[str]]
    stability: pd.DataFrame
    comparison: pd.DataFrame


def _stability(scores: dict[str, pd.Series], top: int) -> pd.DataFrame:
    if len(scores) > 1:
        return ranking_stability(scores, top=top)
    values = next(iter(scores.values()))
    if values.nunique() < 2:
        raise DataError("No variation in importance on the common genes")
    rank = gene_importance(values).rank(ascending=False, method="first")
    return pd.DataFrame(
        {
            "top_count": rank.le(top).astype(int),
            "top_fraction": rank.le(top).astype(float),
            "mean_rank": rank,
            "best_rank": rank,
            "worst_rank": rank,
        }
    )


def rank_gene_panels(
    source: AgeTrajectory,
    rankings: Mapping[str, Mapping[str, Ranking]],
    *,
    top: int = 50,
) -> RankedPanels:
    """Compare methods on a common source universe before opening a target study.

    Supply method names mapped to named fits, each a run directory, importance
    file or gene-indexed scores. Use magnitudes for signed coefficients. Average
    ranks across fits, breaking ties by gene ID. Include the same number of
    genes ranked by absolute endpoint change. Exclude genes absent from any
    input ranking or undetected at both source endpoints. Use source data only.
    """
    if not rankings or "absolute_change" in rankings or not isinstance(top, int) or top < 1:
        raise DataError("Supply rankings and a positive top size. 'absolute_change' is reserved.")
    common = source.genes.index[source.genes.endpoint_detected]
    methods = {}
    for name, runs in rankings.items():
        if not isinstance(name, str) or not name.strip() or not runs:
            raise DataError("Each method needs a name and one or more fits")
        if any(not isinstance(key, str) or not key.strip() for key in runs):
            raise DataError("Use distinct, nonempty fit names")
        scores = {key: gene_importance(value) for key, value in runs.items()}
        for values in scores.values():
            if (values < 0).any():
                raise DataError("Use nonnegative importance scores or coefficient magnitudes")
            common = common.intersection(values.index)
        methods[name] = scores
    if len(common) < max(top, 2):
        raise DataError(f"Only {len(common)} common detected genes for top={top}")
    methods["absolute_change"] = {"source": source.genes.effect.abs()}
    tables = []
    panels = {}
    consensus = {}
    for name, scores in methods.items():
        table = _stability({k: v.loc[common] for k, v in scores.items()}, top)
        table = table.sort_index().sort_values("mean_rank", kind="stable")
        consensus[name] = -table.mean_rank
        panels[name] = table.index[:top].tolist()
        stats = table[["top_count", "top_fraction", "mean_rank", "best_rank", "worst_rank"]]
        tables.append(
            stats.rename_axis("gene")
            .reset_index()
            .assign(method=name, fits=len(scores), selected=table.index.isin(panels[name]))
        )
    return RankedPanels(
        panels, pd.concat(tables, ignore_index=True), compare_rankings(consensus, top=top)
    )


@dataclass(frozen=True)
class GeneReplication:
    """Panel coverage, directional agreement and endpoint sample sensitivity."""

    source: AgeTrajectory
    target: AgeTrajectory
    summary: pd.DataFrame
    genes: pd.DataFrame
    omissions: pd.DataFrame
    warnings: tuple[str, ...]
    min_coverage: float
    rankings: RankedPanels | None

    def report(self, output: str | Path) -> Path:
        """Write a portable HTML review and editable study tables."""
        from .replication_report import write_replication

        return write_replication(self, Path(output))


def _coverage(study: AgeTrajectory, ids: pd.Index) -> pd.Series:
    status = pd.Series("absent", index=ids)
    ambiguous = study.mapping.loc[study.mapping.status.eq("ambiguous"), "gene"]
    status.loc[ids.isin(ambiguous)] = "ambiguous"
    known = ids.intersection(study.genes.index)
    status.loc[known] = np.where(study.genes.loc[known, "detected"], "intermediate_only", "zero")
    status.loc[known[study.genes.loc[known, "endpoint_detected"]]] = "detected"
    return status


def _score(source: AgeTrajectory, target: AgeTrajectory, genes: Sequence[str]) -> pd.DataFrame:
    if isinstance(genes, str) or not len(genes):
        raise DataError("Each panel needs a list of gene IDs")
    ids = pd.Index(genes, name="gene")
    if (
        ids.hasnans
        or not ids.is_unique
        or any(not isinstance(g, str) or not g or g.strip() != g for g in ids)
    ):
        raise DataError("Each panel needs unique, nonempty gene IDs without surrounding whitespace")
    frame = pd.DataFrame(index=ids)
    for prefix, study in (("source", source), ("target", target)):
        frame[prefix + "_status"] = _coverage(study, ids)
        frame[prefix + "_effect"] = study.genes.effect.reindex(ids)
    frame["target_rho"] = target.genes.rho.reindex(ids)
    eligible = frame.source_status.eq("detected")
    both = eligible & frame.target_status.eq("detected")
    sign = np.sign(frame.source_effect)
    frame["agreement"] = (0.5 + 0.5 * sign * np.sign(frame.target_effect)).where(both)
    series = eligible & frame.target_status.isin(["detected", "intermediate_only"])
    frame["signed_rho"] = (sign * frame.target_rho).where(series)
    return frame


def _omissions(source: AgeTrajectory, target: AgeTrajectory, frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    kept = frame.loc[frame.agreement.notna()]
    for name, study, other in (
        ("source", source, kept.target_effect),
        ("target", target, kept.source_effect),
    ):
        if kept.empty:
            break
        changed = study.leave_one_out(kept.index.tolist())
        # Keep membership fixed, even if omitting a sample removes the last detection.
        rates = (0.5 + 0.5 * np.sign(changed) * np.sign(other)).mean(axis=1, skipna=False)
        rows.append(
            pd.DataFrame(
                {
                    "study": name,
                    "sample": changed.index,
                    "age": study.samples.loc[changed.index, "age"].to_numpy(),
                    "agreement": rates.to_numpy(),
                    "delta": rates.to_numpy() - kept.agreement.mean(),
                }
            )
        )
    if not rows:
        return pd.DataFrame(columns=["study", "sample", "age", "agreement", "delta"])
    return pd.concat(rows, ignore_index=True)


def _summary(table: pd.DataFrame, threshold: float) -> dict[str, Any]:
    score = table.agreement.dropna()
    coverage = len(score) / len(table)
    return {
        "selected": len(table),
        "measured": len(score),
        "coverage": coverage,
        "coverage_ok": bool(len(score) and coverage >= threshold),
        "agree": int(score.eq(1).sum()),
        "oppose": int(score.eq(0).sum()),
        "ties": int(score.eq(0.5).sum()),
        "agreement": score.mean(),
        "agreement_points": float(score.sum()),
        "series_measured": int(table.signed_rho.count()),
        "signed_rho": table.signed_rho.mean(),
    }


def _review(source: AgeTrajectory, target: AgeTrajectory) -> list[str]:
    if source is target:
        raise DataError("Provide a separate target study")
    if source.units != target.units:
        raise DataError("The age units differ. Convert them before comparison.")
    warnings = [f"Source · {s}" for s in source.warnings] + [
        f"Target · {s}" for s in target.warnings
    ]
    if not source.samples.index.intersection(target.samples.index).empty:
        warnings.append("Sample IDs overlap. Check whether the two studies share material.")
    if not source.means.index[[0, -1]].equals(target.means.index[[0, -1]]):
        warnings.append("Age windows differ. Interpret agreement over the stated intervals only.")
    return warnings


def replicate_genes(
    source: AgeTrajectory,
    target: AgeTrajectory,
    panels: Mapping[str, Sequence[str]] | RankedPanels,
    *,
    min_coverage: float = 0.8,
    output: str | Path | None = None,
) -> GeneReplication:
    """Test fixed gene lists for directional agreement in an independent cohort.

    A gene needs a unique ID and expression at either endpoint in each study
    to score agreement. A match earns one point and a tie earns half.
    The summary reports agreement_points out of the full number selected
    and agreement as the mean over measured genes only. Unmeasured genes
    earn no points and do not count as opposing changes.
    For the signed Spearman trend the target can be detected
    at any age. Positive scores indicate agreement with the source direction.
    Below min_coverage the endpoint result is descriptive and flagged. Omit
    one sample at a time while keeping panels, windows and eligible genes fixed.
    This analysis does not assess predictive accuracy or establish causality.
    """
    warnings = _review(source, target)
    ranked = panels if isinstance(panels, RankedPanels) else None
    lists = panels.panels if isinstance(panels, RankedPanels) else panels
    if not lists or not 0 <= min_coverage <= 1:
        raise DataError("Supply one or more panels and a coverage threshold between 0 and 1")
    summary, details, omissions = [], [], []
    for name, genes in lists.items():
        if not isinstance(name, str) or not name.strip():
            raise DataError("Give each panel a nonempty name")
        table = _score(source, target, genes)
        row = _summary(table, min_coverage)
        if not row["coverage_ok"]:
            warnings.append(f"{name} has insufficient endpoint coverage. Treat as inconclusive.")
        summary.append({"panel": name, **row})
        details.append(table.reset_index().assign(panel=name))
        omitted = _omissions(source, target, table)
        omissions.append(omitted.assign(panel=name))
    result = GeneReplication(
        source,
        target,
        pd.DataFrame(summary),
        pd.concat(details, ignore_index=True),
        pd.concat([t for t in omissions if not t.empty] or omissions[:1], ignore_index=True),
        tuple(warnings),
        min_coverage,
        ranked,
    )
    if output is not None:
        result.report(output)
    return result
