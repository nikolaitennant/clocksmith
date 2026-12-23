"""Reading a dataset, and where its results go.

A dataset is one AnnData file (``data.file``), or an AnnData object passed
from memory. Everything clocksmith writes about it goes to one folder,
``<output.root>/<data.name>/``::

    split.json              the held-out cells, chosen once
    summary.csv             every run, with what it predicted and its scores
    <run>/                  one folder per run
    batch_corrected.h5ad    written by `clocksmith batch-correct`
    eda/                    written by `clocksmith eda`
"""

from __future__ import annotations

import csv
import gzip
import re
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import pandas as pd

from ..config import Config
from ..errors import DataError

BATCH_CORRECTED_FILE = "batch_corrected.h5ad"
# Marks cells whose .X already holds the counts layer, so it is not moved twice.
_FROM_LAYER = "clocksmith_counts_layer"


def named_layers(cells: ad.AnnData) -> list[str]:
    """List extra expression sources. AnnData 0.13 also maps the main X matrix to None."""
    return [key for key in cells.layers if key is not None]


def select_expression(
    cells: ad.AnnData, layer: str | None, *, explicit: bool = False
) -> ad.AnnData:
    """Select a query matrix once, preserving its gene identifiers."""
    if layer is None:
        if explicit and (cells.raw is not None or named_layers(cells)):
            raise DataError("Multiple expression sources. Set layer='X' or give a layer name.")
        return cells
    if layer == "X":
        if "X" in cells.layers:
            raise DataError("Rename the layer named 'X' to distinguish it from the main matrix.")
        return cells
    if layer == "raw" and cells.raw is not None:
        if "raw" in cells.layers:
            raise DataError(
                "Both .raw and a layer named 'raw' exist. Rename that layer or supply "
                "cells.raw.to_adata() with layer='X'."
            )
        return cells.raw.to_adata()
    if layer not in cells.layers:
        raise DataError(
            f"Unknown layer for data.layer={layer!r}. Available layers: {named_layers(cells)}"
        )
    return ad.AnnData(cells.layers[layer], obs=cells.obs, var=cells.var, obsm=dict(cells.obsm))


def read_table(path: Path, *, text: bool = False, sep: str | None = None) -> pd.DataFrame:
    """Read a labelled matrix or annotation table without guessing its index."""
    if sep is None:
        sep = "," if ".csv" in path.suffixes else "\t"
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        header = next(csv.reader(stream, delimiter=sep), [])
    if len(header) < 2 or len(set(header)) != len(header) or "" in header[1:]:
        raise DataError(f"Expected distinct, nonempty columns and an ID field in {path.name}")
    # Any metadata column can be the sample key. Inferring numbers merges "01" and "1".
    try:
        frame = pd.read_csv(path, sep=sep, dtype=str if text else {0: str}, keep_default_na=False)
    except pd.errors.ParserError as exc:
        raise DataError(f"Check the number of fields in each row of {path.name}") from exc
    # With an extra field, pandas can silently use the first column as an implicit index.
    if not isinstance(frame.index, pd.RangeIndex):
        raise DataError(f"More fields than column names in {path.name}. Include the ID header.")
    return frame.set_index(frame.columns[0])


def dataset_name(config: Config) -> str:
    """Name of the dataset's results folder: ``data.name``, or the file's name."""
    if config.data.name:
        name = config.data.name
    elif config.data.file is not None:
        name = Path(config.data.file).stem
    else:
        raise DataError(
            "No dataset given. Pass a .h5ad file (clocksmith train cells.h5ad), set "
            "data.file, or name the data with data.name when passing an AnnData."
        )
    return re.sub(r"[^\w.-]+", "_", name)


def dataset_dir(config: Config) -> Path:
    """Folder holding everything written about the dataset."""
    return config.output.root / dataset_name(config)


def load(config: Config, adata: ad.AnnData | None = None) -> ad.AnnData:
    """Return the cells a run uses: the batch-corrected copy if asked for, else the data.

    Parameters
    ----------
    config
        Names the file, and whether to use the batch-corrected copy.
    adata
        Cells already in memory, used instead of reading ``data.file``.
    """
    if config.data.batch_corrected:
        path = dataset_dir(config) / BATCH_CORRECTED_FILE
        if not path.exists():
            raise DataError(f"No batch-corrected data at {path}. Run `clocksmith batch-correct`.")
        return ad.read_h5ad(path)
    if adata is not None:
        return _counts(adata, config)
    if config.data.file is None:
        raise DataError(
            "This run was trained on cells passed from memory, so clocksmith cannot read "
            "them again: pass the cells as well, e.g. clocksmith.evaluate(run, adata)."
        )
    path = Path(config.data.file)
    if not path.is_file():
        raise DataError(f"data.file is {path}, which does not exist")
    return _counts(ad.read_h5ad(path), config)


def _counts(adata: ad.AnnData, config: Config) -> ad.AnnData:
    """Put the layer named by ``data.layer`` in ``.X``, without copying the cells."""
    layer = config.data.layer
    if layer is None or adata.uns.get(_FROM_LAYER) == layer:
        return adata
    selected = select_expression(adata, layer)
    if selected is not adata:
        selected.uns[_FROM_LAYER] = layer
    return selected


@dataclass(frozen=True)
class GeneLists:
    """Chromosome annotation used by the gene filters.

    A list the enabled filters never consult is ``None`` rather than empty,
    so a filter cannot silently treat an unread list as holding no genes.
    """

    autosomal: frozenset[str] | None = None
    sex: frozenset[str] | None = None


def read_gene_lists(config: Config) -> GeneLists:
    """Read the gene-name files the enabled filters need, and only those."""
    lists: dict[str, frozenset[str]] = {}
    for name in sorted(config.genes.needed_gene_lists):
        key = f"{name}_genes"
        path = getattr(config.genes, key)
        if path is None:
            raise DataError(
                f"The gene filters in this config need genes.{key}: a file listing "
                f"{name} genes, one name per line"
            )
        if not Path(path).is_file():
            raise DataError(f"genes.{key} is {path}, which does not exist")
        lists[name] = frozenset(
            pd.read_csv(path, header=None, dtype=str, keep_default_na=False)[0].str.strip()
        )
    return GeneLists(**lists)
