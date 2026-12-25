"""Link a fixed clock ranking to a matched expression contrast."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import numpy as np
import pandas as pd

from ..errors import DataError
from .rankings import _panel_ranks, gene_importance


def directional_overlap(
    ranking: str | Path | pd.Series | pd.DataFrame,
    expression: pd.DataFrame,
    *,
    top: int = 50,
    effect: str = "logfoldchanges",
    cutoff: float | None = 0.05,
    universe: Collection[str] | None = None,
) -> pd.DataFrame:
    """Match a clock's top genes to one expression contrast by exact identifier.

    Rank before intersecting. Genes missing from the contrast stay in the
    table and are never replaced with lower-ranked genes. Supply one row
    per gene, a signed effect (case minus reference) and adjusted p-values
    in q. Positive and negative changes are reported separately. Direction
    refers to expression, never the sign of the SHAP contribution.

    Set effect="delta_log2_cpm" for sample-level contrasts. Set cutoff=None
    to inspect directions without claiming significance. An optional universe
    restricts eligible genes without silently reranking the clock.
    """
    if isinstance(top, bool) or not isinstance(top, int) or top < 1:
        raise DataError("top must be a positive integer")
    if cutoff is not None and not 0 < cutoff <= 1:
        raise DataError("Choose an adjusted p-value cutoff in (0, 1] or None")
    ids = _gene_ids(expression, effect, cutoff)
    scores = gene_importance(ranking)
    if len(scores) < top:
        raise DataError(f"Only {len(scores)} ranked genes for a top-{top} list")
    _panel_ranks(scores, top, "clock ranking")
    if isinstance(universe, str):
        raise DataError("Supply a collection of gene IDs")
    tested = set(ids) if universe is None else set(ids).intersection(universe)
    if not tested.intersection(scores.index):
        raise DataError("No common measured genes. Check species and identifier mapping.")
    frame = expression.set_index(ids)
    chosen = scores.head(top)
    changes = _numbers(frame[effect], effect).reindex(chosen.index)
    q = _numbers(frame["q"], "q") if "q" in frame else pd.Series(dtype=float)
    if not q.dropna().between(0, 1).all():
        raise DataError("Adjusted p-values must be in [0, 1]")
    q = q.reindex(chosen.index)
    direction = pd.Series("unchanged", index=chosen.index)
    direction.loc[changes.gt(0)] = "up"
    direction.loc[changes.lt(0)] = "down"
    if cutoff is not None:
        direction.loc[q.ge(cutoff)] = "outside cutoff"
        direction.loc[q.isna()] = "untested"
    direction.loc[changes.isna()] = "untested"
    direction.loc[~chosen.index.isin(tested)] = "outside universe"
    direction.loc[~chosen.index.isin(ids)] = "unmeasured"
    return pd.DataFrame(
        {
            "rank": np.arange(1, top + 1),
            "gene": chosen.index,
            "importance": chosen.to_numpy(),
            "effect": changes.to_numpy(),
            "q": q.to_numpy(),
            "direction": direction.to_numpy(),
            "selection": "effect only" if cutoff is None else f"q < {cutoff:g}",
            "common_genes": len(tested.intersection(scores.index)),
        }
    )


def _gene_ids(expression: pd.DataFrame, effect: str, cutoff: float | None) -> pd.Series:
    required = {"gene", effect}
    if cutoff is not None:
        required.add("q")
    if not expression.columns.is_unique or not required.issubset(expression):
        raise DataError(f"Supply expression columns {sorted(required)} exactly once")
    if expression.empty or expression.gene.isna().any():
        raise DataError("Supply a nonempty contrast with complete gene identifiers")
    ids = expression.gene.astype(str)
    if ids.str.strip().eq("").any() or not ids.is_unique:
        raise DataError("Use one matched contrast with unique, nonempty gene IDs")
    for key in ("group", "reference", "age", "sex", "cell_type", "method"):
        if key in expression and (
            expression[key].isna().any() or not expression[key].eq(expression[key].iloc[0]).all()
        ):
            raise DataError(f"Match one {key} before comparing genes")
    return ids


def _numbers(values: pd.Series, key: str) -> pd.Series:
    try:
        out = pd.to_numeric(values, errors="raise").astype(float)
    except (ValueError, TypeError) as exc:
        raise DataError(f"Non-numeric expression column {key}") from exc
    if np.isinf(out.to_numpy()).any():
        raise DataError(f"Infinite values in {key}")
    return out


def read_gmt(path: str | Path) -> dict[str, set[str]]:
    """Read a local, tab-delimited GMT pathway collection for clocksmith.enrich.

    Each row needs a unique term, a description and at least one member.
    Record the annotation release alongside the file. No network lookup
    or gene name conversion takes place.
    """
    sets: dict[str, set[str]] = {}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            fields = [s.strip() for s in line.rstrip("\r\n").split("\t")]
            name = fields[0]
            if len(fields) < 3 or not name or name in sets or not all(fields[2:]):
                raise DataError(f"Malformed or repeated GMT term on line {number}")
            sets[name] = set(fields[2:])
    if not sets:
        raise DataError("Empty GMT collection")
    return sets
