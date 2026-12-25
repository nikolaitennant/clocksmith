"""Expression identity and explicit cell filtering for raw-count datasets."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from ..errors import DataError

# Biological subjects can have multiple technical samples or libraries.
SUBJECT_IDS = tuple(
    key
    for kind in ("donor", "subject", "animal", "mouse", "patient")
    for key in (kind, f"{kind}_id")
)


def checked_ids(values: pd.Series, label: str = "sample IDs") -> pd.Series:
    """Keep grouping identical before and after conversion to text."""
    names = values.astype(str)
    if values.isna().any() or names.str.strip().ne(names).any() or names.eq("").any():
        raise DataError(f"Require complete {label} without surrounding whitespace")
    # An integer 1 and the string "1" can silently merge separate donors.
    unique = values.unique()
    if len(unique) != names.nunique() or not pd.Index(unique).astype(str).is_unique:
        raise DataError(f"Ambiguous {label} after conversion to text")
    return names


def check_subject_samples(obs: pd.DataFrame, sample: str, *, subject: str | None = None) -> None:
    """Check recognised subject IDs and any explicitly declared grouping key."""
    for column in obs:
        if column == sample or (column != subject and str(column).casefold() not in SUBJECT_IDS):
            continue
        ids = checked_ids(obs[column], str(column))
        if obs[sample].groupby(ids, observed=True).nunique().gt(1).any():
            raise DataError(
                f"Multiple {sample!r} values belong to one {column!r}. "
                f"For technical replicates, set sample={column!r} so each subject counts once."
            )


def identity_warnings(cells: ad.AnnData) -> list[str]:
    """Identify ambiguous labels without inventing new identifiers."""
    findings = []
    for kind, names in (("cell", cells.obs_names), ("gene", cells.var_names)):
        duplicates = names[names.duplicated()]
        if len(duplicates):
            findings.append(
                f"{len(duplicates):,} duplicate {kind} IDs (e.g. {duplicates[0]!r}). "
                "Check sample prefixes and identifier mapping before training."
            )
        if names.isna().any() or names.astype(str).str.strip().isin([""]).any():
            findings.append(f"Missing or blank {kind} IDs. Supply stable identifiers.")
    return findings


def require_ids(cells: ad.AnnData) -> None:
    """Refuse ambiguous cell or gene lookup before writing a split or model."""
    problems = identity_warnings(cells)
    if problems:
        raise DataError("Cell and gene names must be unique. " + " ".join(problems))


def _blocks(cells: ad.AnnData) -> Iterator[tuple[slice, sparse.csr_matrix]]:
    """Canonicalise sparse indices, repeated entries and explicit zeros on copies."""
    size = max(1, min(4096, 4_000_000 // max(1, cells.n_vars)))
    for start in range(0, cells.n_obs, size):
        rows = slice(start, min(start + size, cells.n_obs))
        if cells[rows].X is None:
            raise DataError("No expression matrix in .X. Select a raw counts layer.")
        matrix = sparse.csr_matrix(cells[rows].X, copy=True)
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        matrix.sort_indices()
        yield rows, matrix


def expression_signature(cells: ad.AnnData) -> str:
    """Recognise a full copy even when storage type or row and gene order change."""
    ordered = cells[cells.obs_names.argsort(), cells.var_names.argsort()]
    digest = hashlib.sha256(np.asarray(ordered.shape, dtype="<i8").tobytes())
    for _, block in _blocks(ordered):
        for values in (block.indptr, block.indices):
            digest.update(values.astype("<i8", copy=False).tobytes())
        digest.update(block.data.astype("<f8", copy=False).tobytes())
    return digest.hexdigest()


def profile_ids(cells: ad.AnnData) -> pd.Series:
    """Digest nonempty expression profiles with bounded working memory."""
    keys: list[bytes | None] = []
    for _, block in _blocks(cells):
        for start, stop in zip(block.indptr[:-1], block.indptr[1:], strict=True):
            if start == stop:
                keys.append(None)
                continue
            digest = hashlib.blake2b(digest_size=16)
            digest.update(block.indices[start:stop].astype("<i8", copy=False).tobytes())
            digest.update(block.data[start:stop].tobytes())
            keys.append(digest.digest())
    return pd.Series(keys, index=cells.obs_names, dtype=object)


def qc_cells(
    data: ad.AnnData | str | Path,
    *,
    min_counts: int = 1,
    min_genes: int = 1,
    layer: str | None = None,
) -> tuple[ad.AnnData, pd.DataFrame]:
    """Return a filtered copy and an audit table covering every input cell.

    Pass raw counts in X or specify a layer, which stays in its original slot.
    Thresholds apply per cell. No sample filtering, gene selection, scaling or
    duplicate removal is inferred from the dataset.
    """
    if min_counts < 0 or min_genes < 0:
        raise DataError("min_counts and min_genes must be non-negative")
    cells = ad.read_h5ad(data) if isinstance(data, str | Path) else data
    require_ids(cells)
    if layer is not None and layer not in cells.layers:
        raise DataError(f"Missing counts layer {layer!r}")
    counts = cells if layer is None else ad.AnnData(cells.layers[layer], obs=cells.obs)
    totals = np.empty(cells.n_obs, dtype=float)
    detected = np.empty(cells.n_obs, dtype=int)
    for rows, block in _blocks(counts):
        if not np.isfinite(block.data).all() or (block.data < 0).any():
            raise DataError("QC requires finite non-negative counts. Check the layer.")
        totals[rows] = np.asarray(block.sum(axis=1, dtype=np.float64)).ravel()
        detected[rows] = np.diff(block.indptr)
    keep = (totals >= min_counts) & (detected >= min_genes)
    report = pd.DataFrame(
        {"total_counts": totals, "detected_genes": detected, "keep": keep},
        index=cells.obs_names,
    )
    if not keep.any():
        raise DataError("No cells meet these QC thresholds. Review min_counts and min_genes.")
    return cells[keep].copy(), report
