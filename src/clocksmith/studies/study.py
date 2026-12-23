"""The study cohort and its reproducible preprocessing decisions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import anndata as ad
import pandas as pd

from ..config import Config
from ..data.checks import DataCheck, inspect_cells
from ..data.io import named_layers
from ..data.prepare import target_values
from ..data.quality import checked_ids
from ..errors import ConfigError, DataError
from .inputs import Metadata, Source, cell_quality, pseudobulk, read_data, suggestions

if TYPE_CHECKING:
    from .engine import Benchmark

Recipe = Literal["inspect", "auto", "manual", "raw", "log", "scvi"]


@dataclass
class Study:
    """Audited cohort, explicit sample identity and fixed preprocessing choices."""

    cells: ad.AnnData
    age: str
    sample: str | None
    batch: str | None
    cell_type: str | None
    sex: str | None
    units: str
    recipe: Recipe
    audit: pd.DataFrame
    check: DataCheck
    settings: dict[str, Any]
    decisions: dict[str, Any]
    source: Path | None
    parent: Study | None = None
    aggregation: dict[str, Any] | None = None
    aggregation_audit: pd.DataFrame | None = None

    def report(self, output: str | Path | None = None) -> dict[str, Any]:
        """Summarize retention, study design and possible confounders without training."""
        result = {
            **asdict(self.check),
            "input_cells": len(self.audit),
            "excluded": int((~self.audit.keep).sum()),
            "recipe": self.recipe,
            "sample_column": self.sample,
            "age_column": self.age,
            "age_units": self.units,
            "samples": self.retention().reset_index().to_dict(orient="records"),
        }
        if output is not None:
            from .report import write_review

            write_review(self, Path(output), result)
        return result

    def retention(self) -> pd.DataFrame:
        """Report retained cells and median depth for every original sample."""
        group = self.audit.groupby("sample_id", observed=True)
        return group.agg(
            cells=("keep", "size"),
            retained=("keep", "sum"),
            median_counts=("total_counts", "median"),
            median_genes=("detected_genes", "median"),
        )

    def bulk(self, *, by_cell_type: bool = False, min_cells: int = 1) -> Study:
        """Make one summed expression profile per sample or sample and cell type."""
        if self.sample is None or (by_cell_type and not self.cell_type):
            raise DataError("Pseudobulk needs sample IDs and the requested cell type field")
        by = [self.cell_type] if by_cell_type and self.cell_type else []
        keep = [x for x in (self.age, self.batch, self.sex) if x]
        data = pseudobulk(self.cells, sample=self.sample, by=by, keep=keep, min_cells=min_cells)
        if self.aggregation is not None:
            raise DataError("Counts have already been aggregated")
        result = prepare(
            data,
            layer="X",
            age=self.age,
            sample=self.sample,
            batch=self.batch,
            units=self.units,
            sex=self.sex,
            cell_type=self.cell_type if by else None,
            preprocessing=self.recipe,
            highly_variable=self.settings["genes.highly_variable"],
        )
        result.parent = self
        if min_cells > 1:
            groups = self.cells.obs.groupby([self.sample, *by], observed=True)
            sizes = groups[self.age].transform("size")
            excluded = sizes[sizes < min_cells].index
            result.decisions["excluded_small_groups"] = len(excluded)
            result.aggregation_audit = self.audit.copy()
            result.aggregation_audit.loc[excluded, "keep"] = False
            result.aggregation_audit.loc[excluded, "reason"] = "bulk_min_cells"

        result.source = self.source
        result.aggregation = {"by_cell_type": by_cell_type, "min_cells": min_cells}
        return result

    def benchmark(self, **options: Any) -> Benchmark:
        """Run the same grouped study as the command line."""
        from .engine import benchmark

        return benchmark(self, **options)


def prediction_field(name: str) -> bool:
    """Fields generated during prediction cannot supply independent metadata."""
    return name.startswith(("probability_", "expected_", "clocksmith_")) or name in (
        "predicted",
        "disagreement",
    )


def reject_predictions(obs: pd.DataFrame) -> None:
    """Protect existing metadata against accidental overwrites during prediction."""
    reserved = [c for c in obs if prediction_field(str(c))]
    if reserved:
        raise DataError(f"Rename these prediction columns before scoring {reserved}")


def _resolve(
    obs: pd.DataFrame, key: str, value: str | None, *, required: bool = False
) -> str | None:
    candidates = suggestions(obs)[key]
    if value is None:
        if len(candidates) > 1 and (required or key == "sample"):
            raise DataError(f"Several possible {key} columns: {candidates}. Set {key}= explicitly.")
        if len(candidates) == 1:
            value = candidates[0]
    if (required and not value) or (value and value not in obs.columns):
        raise DataError(f"Specify an existing {key} column. Available: {list(obs.columns)}")
    return value


def _screen(
    cells: ad.AnnData,
    sample: str | None,
    recipe: Recipe,
    limits: Mapping[str, Any],
    mito_prefix: str | None,
    doublets: bool,
) -> pd.DataFrame:
    audit = cell_quality(cells, sample, mito_prefix=mito_prefix, doublets=doublets)
    if recipe in ("auto", "raw", "log", "scvi") and audit.fractional.any():
        raise DataError(
            "Fractional expression. Choose a raw layer or preprocessing='manual' for "
            "prepared values."
        )
    rules = {
        "min_counts": ("total_counts", "lt"),
        "min_genes": ("detected_genes", "lt"),
        "max_counts": ("total_counts", "gt"),
        "max_genes": ("detected_genes", "gt"),
        "max_mito_percent": ("mito_percent", "gt"),
        "max_doublet_score": ("doublet_score", "gt"),
    }
    audit["reason"] = ""
    for name, value in limits.items():
        if name not in rules or rules[name][0] not in audit:
            raise ConfigError(
                f"Unknown or unavailable QC threshold {name}. Check marker and doublet settings."
            )
        column, op = rules[name]
        if not isinstance(value, (int, float)) or not 0 <= value < float("inf"):
            raise ConfigError(f"Invalid QC threshold {name}")
        bad = getattr(audit[column], op)(value)
        audit.loc[bad, "reason"] += name + " "
    audit["reason"] = audit.reason.str.strip()
    audit["keep"] = audit.reason.eq("")
    if not audit.keep.any():
        raise DataError("QC thresholds exclude all cells")
    return audit


def _choose_layer(data: Source, preprocessing: Recipe, layer: str | None) -> Source:
    if layer is None and preprocessing not in {"manual", "inspect"}:
        original = data if isinstance(data, ad.AnnData) else None
        if original is None and Path(str(data)).suffix == ".h5ad":
            original = ad.read_h5ad(data)
            data_in: Source = original
        else:
            data_in = data
        if original is not None and (original.raw is not None or named_layers(original)):
            raise DataError("Multiple expression sources. Set layer='X' or give a layer name.")
    else:
        data_in = data
    return data_in


def prepare(
    data: Source,
    *,
    age: str | None = None,
    sample: str | None = None,
    batch: str | None = None,
    cell_type: str | None = None,
    sex: str | None = None,
    units: str = "unspecified",
    preprocessing: Recipe = "auto",
    layer: str | None = None,
    metadata: Metadata | None = None,
    genes_in_rows: bool = False,
    gene_ids: bool = False,
    qc: Mapping[str, float] | None = None,
    mito_prefix: str | None = None,
    doublets: bool = False,
    highly_variable: int | None = None,
    expect_zero: Sequence[tuple[str, str, str]] = (),
) -> Study:
    """Prepare an analysis without mutating the input or fitting on test cells.

    Auto requests log1p after scaling each cell's selected counts to 10,000.
    Raw preserves counts. Manual preserves user-supplied nonnegative data.
    Inspect is read-only. Filtering requires explicit QC thresholds.
    """
    if preprocessing not in ("auto", "raw", "log", "manual", "inspect", "scvi"):
        raise ConfigError(f"Unknown preprocessing choice {preprocessing}")
    if preprocessing == "inspect" and qc:
        raise ConfigError("Inspection cannot exclude cells")
    data_in = _choose_layer(data, preprocessing, layer)
    cells = read_data(
        data_in,
        metadata=metadata,
        layer=None if layer == "X" else layer,
        genes_in_rows=genes_in_rows,
        gene_ids=gene_ids,
    )
    reject_predictions(cells.obs)
    age = _resolve(cells.obs, "age", age, required=True)
    assert age is not None
    sample = _resolve(cells.obs, "sample", sample)
    batch = _resolve(cells.obs, "batch", batch)
    cell_type = _resolve(cells.obs, "cell_type", cell_type)
    sex = _resolve(cells.obs, "sex", sex)
    if age in (sample, batch, sex, cell_type):
        raise DataError("The target cannot be the sample, batch, sex or cell type")
    if preprocessing == "scvi" and not batch:
        raise DataError("scVI requires an explicit batch column")
    if preprocessing == "manual" and highly_variable:
        raise ConfigError("Supply preselected features for manually transformed data")
    fields = [k for k in (age, sample, batch, cell_type, sex) if k]
    for name in fields:
        target_values(cells, name)
    if sample:
        checked_ids(cells.obs[sample])
    audit = _screen(cells, sample, preprocessing, qc or {}, mito_prefix, doublets)
    for name in dict.fromkeys(fields):
        audit["obs." + name] = cells.obs[name].to_numpy()
    if not audit.keep.all():
        cells = cells[audit.keep.to_numpy()].copy()
    settings = {
        "data.target": age,
        "normalize": preprocessing == "scvi",
        "target_sum": 10000.0 if preprocessing in ("auto", "log") else None,
        "genes.highly_variable": highly_variable,
    }
    if batch:
        settings["batch_correction.batch_column"] = batch
    report = inspect_cells(
        cells,
        Config().with_overrides(settings),
        sample=sample,
        batch=batch,
        group_by=[sex] if sample and sex else [],
        expect_zero=expect_zero,
        profiles=True,
    )
    decisions = {
        "age": age,
        "sample": sample,
        "batch": batch,
        "cell_type": cell_type,
        "sex": sex,
        "units": units,
        "layer": layer,
        "qc": dict(qc or {}),
        "mito_prefix": mito_prefix,
        "preprocessing": preprocessing,
        "genes_in_rows": genes_in_rows,
        "gene_ids": gene_ids,
        "highly_variable": highly_variable,
        "doublets": doublets,
        "expect_zero": list(expect_zero),
    }
    source = (
        None
        if isinstance(data, ad.AnnData) or isinstance(metadata, pd.DataFrame)
        else Path(data).resolve()
    )
    if isinstance(metadata, (str, Path)):
        decisions["metadata"] = str(Path(metadata).resolve())
    return Study(
        cells,
        age,
        sample,
        batch,
        cell_type,
        sex,
        units,
        preprocessing,
        audit,
        report,
        settings,
        decisions,
        source,
    )
