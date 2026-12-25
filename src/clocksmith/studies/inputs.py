"""Read counts with explicit orientation and audit sample-specific quality."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeAlias, cast

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from ..data.io import named_layers, read_table, select_expression
from ..data.quality import SUBJECT_IDS, _blocks, check_subject_samples, checked_ids, require_ids
from ..errors import DataError

Source: TypeAlias = str | Path | ad.AnnData
Metadata = str | Path | pd.DataFrame
ALIASES = {
    "age": (
        "age",
        "age_days",
        "age_months",
        "age_years",
        "donor_age",
        "chronological_age",
        "timepoint",
    ),
    "sample": (*SUBJECT_IDS, "sample", "sample_id", "library", "library_id"),
    "batch": ("batch", "batch_id", "sequencing_batch", "dataset", "study"),
    "cell_type": (
        "cell_type",
        "celltype",
        "cell_type_label",
        "afca_annotation_broad",
        "annotation",
    ),
    "sex": ("sex", "gender"),
}


def _mate(folder: Path, names: Sequence[str]) -> Path:
    options = [
        folder / (n + suffix)
        for n in names
        for suffix in ("", ".gz")
        if (folder / (n + suffix)).is_file()
    ]
    if not options:
        raise DataError(f"Missing {names[0]} next to the Matrix Market file")
    return options[0]


def _ten_x(path: Path, feature: int) -> ad.AnnData:
    directory = path if path.is_dir() else path.parent
    matrix = _mate(directory, ["matrix.mtx"]) if path.is_dir() else path
    features = pd.read_csv(
        _mate(directory, ["features.tsv", "genes.tsv"]),
        sep="\t",
        header=None,
        dtype=str,
        keep_default_na=False,
    )
    barcodes = pd.read_csv(
        _mate(directory, ["barcodes.tsv"]), sep="\t", header=None, dtype=str, keep_default_na=False
    )[0]
    if features.shape[1] == 1:
        feature = 0
    if "spmatrix" in inspect.signature(mmread).parameters:
        values = mmread(matrix, spmatrix=True)
    else:
        values = mmread(matrix)
    counts = sparse.csr_matrix(values.T)
    if counts.shape != (len(barcodes), len(features)) or feature not in features:
        raise DataError("Expected genes by cells, matching features.tsv and barcodes.tsv")
    select = (
        features[2].eq("Gene Expression").to_numpy()
        if 2 in features
        else np.ones(len(features), bool)
    )
    var = pd.DataFrame({"gene_id": features[0].to_numpy()}, index=features[feature].to_numpy())
    if 1 in features:
        var["symbol"] = features[1].to_numpy()
    return ad.AnnData(
        counts[:, select], obs=pd.DataFrame(index=barcodes.to_numpy()), var=var.loc[select].copy()
    )


def _load(data: Source, gene_ids: bool, genes_in_rows: bool) -> ad.AnnData:
    if isinstance(data, ad.AnnData):
        cells = data
    else:
        path = Path(data)
        if path.is_dir() or ".mtx" in path.suffixes:
            cells = _ten_x(path, 0 if gene_ids else 1)
        elif path.suffix == ".h5ad":
            cells = ad.read_h5ad(path)
        elif path.suffix == ".h5":
            import scanpy as sc

            cells = sc.read_10x_h5(path)
            if gene_ids:
                cells.var_names = cells.var["gene_ids"].astype(str)
        elif any(x in path.suffixes for x in (".csv", ".tsv", ".txt")):
            frame = read_table(path)
            frame = frame.T if genes_in_rows else frame
            try:
                cells = ad.AnnData(
                    sparse.csr_matrix(frame.to_numpy(np.float32)),
                    obs=pd.DataFrame(index=frame.index),
                    var=pd.DataFrame(index=frame.columns),
                )
            except ValueError as exc:
                raise DataError("Expression tables must contain numeric values only") from exc
        else:
            raise DataError("Expected .h5ad, 10x H5 or Matrix Market, CSV or TSV")
    return cells


def explicit_source(data: Source, layer: str | None) -> Source:
    """Require a matrix choice for both training and transfer, loading h5ad only once."""
    if layer is not None:
        return data
    if not isinstance(data, ad.AnnData) and Path(data).suffix == ".h5ad":
        data = ad.read_h5ad(data)
    if isinstance(data, ad.AnnData) and (data.raw is not None or named_layers(data)):
        raise DataError("Multiple expression sources. Set layer='X' or give a layer name.")
    return data


def read_data(
    data: Source,
    *,
    metadata: Metadata | None = None,
    layer: str | None = None,
    genes_in_rows: bool = False,
    gene_ids: bool = False,
) -> ad.AnnData:
    """Load h5ad, 10x H5 or Matrix Market, or a labelled CSV/TSV.

    Tables default to cells by genes. Supply a metadata table indexed by exact
    cell ID, including sample prefixes. Annotation files load as text to preserve
    sample IDs. Matrix Market expects 10x orientation.
    Set gene_ids to select gene IDs instead of symbols for 10x files.
    """
    cells = _load(data, gene_ids, genes_in_rows)
    require_ids(cells)
    cells = select_expression(cells, layer)
    require_ids(cells)
    x = cells.X
    if x is None or min(x.shape) == 0:
        raise DataError("Empty matrix. Specify a populated count layer.")
    obs = cells.obs.copy()
    if not obs.columns.is_unique:
        raise DataError("Metadata columns must be unique")
    if metadata is not None:
        table = (
            metadata.copy()
            if isinstance(metadata, pd.DataFrame)
            else read_table(Path(metadata), text=True)
        )
        table.index = table.index.astype(str)
        if not table.index.is_unique or set(obs.index) != set(table.index):
            raise DataError("Metadata must have exactly one row per cell ID with no extra IDs")
        if not table.columns.is_unique or len(obs.columns.intersection(table.columns)):
            raise DataError("Metadata columns must be unique and must not overwrite annotations")
        obs = obs.join(table, how="left", validate="one_to_one")
    return ad.AnnData(x, obs=obs, var=cells.var.copy())


def suggestions(obs: pd.DataFrame) -> dict[str, list[str]]:
    """Suggest plausible fields, keeping ambiguities visible."""
    labels: dict[str, list[str]] = {}
    for name in obs:
        labels.setdefault(str(name).casefold(), []).append(str(name))
    return {
        key: [name for alias in matches for name in labels.get(alias, [])]
        for key, matches in ALIASES.items()
    }


def inspect_data(data: Source, **kwargs: Any) -> dict[str, Any]:
    """Inventory possible matrices and annotations without filtering, splitting or fitting."""
    if isinstance(data, ad.AnnData):
        obj = data
    elif Path(data).suffix == ".h5ad":
        obj = ad.read_h5ad(data)
    else:
        obj = read_data(data, **kwargs)
        kwargs = {}
    from ..data.quality import identity_warnings

    obj_view = read_data(obj, **kwargs) if kwargs else obj
    layers = named_layers(obj)
    matrices = ["X"] if obj.X is not None else []
    if obj.raw is not None:
        matrices.append("raw")
    return {
        "cells": obj.n_obs,
        "genes": obj.n_vars,
        "matrices": [*matrices, *layers],
        "layers": layers,
        "raw_present": obj.raw is not None,
        "suggestions": suggestions(obj_view.obs),
        "columns": list(obj_view.obs.columns),
        "warnings": identity_warnings(obj_view),
    }


def cell_quality(
    cells: ad.AnnData, sample: str | None, *, mito_prefix: str | None, doublets: bool = False
) -> pd.DataFrame:
    """Compute unscaled QC metrics and robust outliers per sample, with optional Scrublet."""
    require_ids(cells)
    audit = pd.DataFrame(index=cells.obs_names)
    audit["sample_id"] = cells.obs[sample].astype(str) if sample else "all"
    totals = np.empty(cells.n_obs)
    detected = np.empty(cells.n_obs, dtype=int)
    mito = np.empty(cells.n_obs)
    marker = cells.var_names.str.startswith(mito_prefix) if mito_prefix else None
    if marker is not None and not marker.any():
        raise DataError(f"No mitochondrial genes matched {mito_prefix!r}. Check organism and IDs.")
    fractional = np.zeros(cells.n_obs, dtype=bool)
    for rows, block in _blocks(cells):
        if not np.isfinite(block.data).all() or (block.data < 0).any():
            raise DataError("Study inputs require finite nonnegative expression")
        totals[rows] = np.asarray(block.sum(axis=1, dtype=np.float64)).ravel()
        detected[rows] = np.diff(block.indptr)
        if marker is not None:
            mito[rows] = np.asarray(block[:, marker].sum(axis=1)).ravel()
        fractional[rows] = np.asarray(cast(Any, block != block.floor()).sum(axis=1)).ravel() > 0
    audit["total_counts"] = totals
    audit["detected_genes"] = detected
    audit["fractional"] = fractional
    if marker is not None:
        audit["mito_percent"] = 100 * mito / np.maximum(totals, 1)
    for key in ["total_counts", "detected_genes"]:
        values = np.log1p(audit[key])
        deviation = (values - values.groupby(audit.sample_id).transform("median")).abs()
        mad = deviation.groupby(audit.sample_id).transform("median")
        audit[key + "_outlier"] = (mad > 0) & (deviation > 5 * mad)
    if doublets:
        if fractional.any():
            raise DataError("Scrublet requires raw counts")
        import scanpy as sc

        scratch = cells.copy()
        try:
            sc.pp.scrublet(scratch, batch_key=sample, random_state=42)
        except (ValueError, IndexError, ImportError) as exc:
            raise DataError(
                f"Doublet scoring failed. Check sample sizes and inputs. {exc}"
            ) from exc
        audit["doublet_score"] = scratch.obs["doublet_score"]
        audit["predicted_doublet"] = scratch.obs["predicted_doublet"]
    return audit


def profile_counts(table: pd.DataFrame, column: str, minimum: int = 1) -> pd.Series:
    """Validate the number of original cells represented by each aggregate."""
    if column not in table or pd.api.types.is_bool_dtype(table[column]):
        raise DataError(f"Supply {column} with a positive cell count for each pooled row.")
    counts = pd.to_numeric(table[column], errors="coerce").astype(float)
    if not np.isfinite(counts).all() or (counts % 1 != 0).any() or (counts < minimum).any():
        raise DataError(f"Each pooled row needs an integer {column} of at least {minimum}.")
    return counts


def cell_fractions(
    table: pd.DataFrame, sample: str, cell_type: str, cell_count: str | None
) -> pd.DataFrame:
    """Return fractions of retained cells, normalised separately for each subject."""
    subjects = table[sample].astype(str)
    types = table[cell_type].astype(str)
    if cell_count is None:
        return pd.crosstab(subjects, types, normalize="index")
    counts = profile_counts(table, cell_count)
    return pd.crosstab(subjects, types, values=counts, aggfunc="sum", normalize="index")


def pseudobulk(
    data: ad.AnnData,
    *,
    sample: str,
    by: Sequence[str] = (),
    keep: Sequence[str] = (),
    min_cells: int = 1,
) -> ad.AnnData:
    """Sum raw counts within independent samples and optional cell-type strata.

    Keep only metadata constant within each aggregated row. Rows remain linked
    to sample IDs so different cell types from one subject stay in the same fold.
    For technical libraries, set sample to the donor and include the library
    in by if you need a separate profile for each library.
    """
    require_ids(data)
    fields = list(dict.fromkeys([sample, *by]))
    extra = [k for k in dict.fromkeys(keep) if k not in fields]
    if "n_cells" in fields + extra:
        raise DataError("Rename n_cells before pooling. It stores the number of cells per group.")
    if (
        isinstance(min_cells, bool)
        or not isinstance(min_cells, (int, np.integer))
        or min_cells < 1
        or not set(fields + extra) <= set(data.obs)
    ):
        raise DataError("Check pseudobulk annotation names and minimum cell count")
    # A sample table can use the grouping field as its index name too.
    frame = data.obs[fields + extra].rename_axis(index=None)
    if frame.isna().any().any():
        raise DataError("Missing pseudobulk labels")
    checked_ids(frame[sample])
    for name in fields[1:]:
        checked_ids(frame[name], f"IDs in '{name}'")
    groups = frame.groupby(fields, observed=True, sort=False)
    if extra:
        conflicts = groups[extra].nunique().gt(1).any()
        if conflicts.any():
            names = ", ".join(repr(k) for k in conflicts.index[conflicts])
            raise DataError(
                f"Within groups defined by {fields}, values vary in {names}. "
                "Check the annotations before pooling. If a donor spans technical batches, "
                "keep the cells separate and group the study by donor."
            )
    codes = groups.ngroup().to_numpy()
    matrix = sparse.csr_matrix(cast(Any, data.X), dtype=np.float64)
    if (
        (matrix.data < 0).any()
        or not np.isfinite(matrix.data).all()
        or (matrix.data % 1 != 0).any()
    ):
        raise DataError("Pseudobulk requires finite nonnegative integer counts")
    design = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))))
    obs = frame.iloc[np.unique(codes, return_index=True)[1]].copy()
    obs["n_cells"] = np.bincount(codes)
    obs.index = pd.Index([f"bulk-{i}" for i in range(len(obs))])
    mask = obs.n_cells.to_numpy() >= min_cells
    if not mask.any():
        raise DataError("No samples meet the pseudobulk minimum")
    # Check the retained cells before dropping subject IDs from the output.
    check_subject_samples(data.obs if mask.all() else data.obs.loc[mask[codes]], sample)
    return ad.AnnData((design @ matrix)[mask], obs=obs[mask].copy(), var=data.var.copy())
