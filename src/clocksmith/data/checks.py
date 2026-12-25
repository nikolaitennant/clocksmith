"""Read-only checks for design and count problems before fitting a clock."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from ..config import Config
from ..errors import DataError
from ..utils.sorting import natural_key
from . import io
from .holdout import with_groups
from .prepare import filter_cells, target_values
from .quality import identity_warnings, profile_ids

logger = logging.getLogger(__name__)

# AnnData uses these compressed formats for sparse counts. Both expose stored
# values directly, so checking a block never needs a dense copy of the atlas.
_COMPRESSED = (sparse.csr_matrix, sparse.csc_matrix, sparse.csr_array, sparse.csc_array)


@dataclass(frozen=True)
class DataCheck:
    """What was checked and which observations need review.

    ``depth_r`` is Pearson's correlation of the numeric target with the median
    total count per sample. It is absent if the sample labels or variation
    needed for that comparison are missing. ``warnings`` contains descriptive
    observations, without making any changes to the inputs.
    """

    n_cells: int
    n_genes: int
    n_samples: int | None
    depth_r: float | None
    warnings: tuple[str, ...]
    duplicate_profiles: int | None = None

    def raise_for_warnings(self) -> None:
        """Require a clean preflight for workflows that opt into strict checking."""
        if self.warnings:
            raise DataError("Review these findings before training:\n" + "\n".join(self.warnings))


def _depth(cells: ad.AnnData, warnings: list[str]) -> np.ndarray:
    """Bound temporary memory even for a view of a large sparse atlas."""
    totals = np.empty(cells.n_obs, dtype=float)
    invalid = fractional = 0
    block_size = max(1, min(4096, 4_000_000 // max(1, cells.n_vars)))
    for start in range(0, cells.n_obs, block_size):
        stop = min(start + block_size, cells.n_obs)
        block = cells[start:stop].X
        if block is None:
            raise DataError("No expression matrix in .X. Set data.layer to the raw counts layer.")
        values = block.data if isinstance(block, _COMPRESSED) else np.asarray(block)
        invalid += int(np.count_nonzero(~np.isfinite(values) | (values < 0)))
        if np.issubdtype(values.dtype, np.floating):
            fractional += int(np.count_nonzero(np.isfinite(values) & (values != np.floor(values))))
        totals[start:stop] = np.asarray(block.sum(axis=1, dtype=np.float64)).ravel()
    if invalid:
        warnings.append(f"{invalid:,} negative or non-finite entries. Check the raw counts layer.")
    if fractional:
        warnings.append(
            f"{fractional:,} non-integer entries. Check whether these are corrected or "
            "normalised values and whether data.layer points to raw counts."
        )
    empty = int((totals == 0).sum())
    if empty:
        warnings.append(f"Cells with zero total counts: {empty:,}.")
    return totals


def _batch_warning(labels: pd.Series, batches: pd.Series, warnings: list[str]) -> None:
    pairs = pd.DataFrame({"label": labels, "batch": batches}).drop_duplicates()
    shared = pairs.duplicated("batch", keep=False)
    targets = set(pairs["label"])
    isolated = targets - set(pairs.loc[shared, "label"])
    if isolated and len(targets) > 1:
        names = sorted(isolated, key=natural_key)
        shown = ", ".join(names[:8]) + (" …" if len(names) > 8 else "")
        warnings.append(
            f"Batch '{batches.name}' isolates {labels.name} {shown}. "
            "For these values the effects of batch and target cannot be separated."
        )

    # Every age can share a batch with another age while whole ranges remain separated.
    if len(targets) - len(isolated) < 2:
        return
    age, values = pd.factorize(pairs["label"])
    batch, _ = pd.factorize(pairs["batch"])
    batch += len(values)
    size = int(batch.max()) + 1
    graph = sparse.csr_matrix((np.ones(len(age)), (age, batch)), shape=(size, size))
    components, _ = connected_components(graph, directed=False)
    if components > len(isolated) + 1:
        warnings.append(
            f"Batch '{batches.name}' separates {labels.name} into {components} disconnected "
            "groups. Comparisons across groups cannot separate age from batch effects."
        )


def _sample_depth(
    labels: pd.Series, samples: pd.Series, depth: np.ndarray, warnings: list[str]
) -> float | None:
    """Each sample contributes one point, regardless of how many cells it contains."""
    numeric = pd.to_numeric(labels, errors="coerce")
    if not np.isfinite(numeric).all() or not np.isfinite(depth).all():
        return None
    table = pd.DataFrame({"target": numeric, "depth": depth}).groupby(samples, sort=False)
    if (table["target"].min() != table["target"].max()).any():
        warnings.append(
            f"Some '{samples.name}' values span several targets. "
            "Skipped the sample-level depth correlation."
        )
        return None
    points = table.agg(target=("target", "first"), depth=("depth", "median"))
    if len(points) < 3 or points["target"].nunique() < 2 or points["depth"].nunique() < 2:
        return None
    r = float(points["target"].corr(points["depth"]))
    if abs(r) >= 0.7:
        warnings.append(
            f"Median sequencing depth tracks {labels.name} across {len(points)} samples "
            f"(r = {r:+.2f}). Compare the clock with the sequencing-depth baseline."
        )
    return r


def _replication(
    labels: pd.Series, samples: pd.Series, groups: list[pd.Series], warnings: list[str]
) -> None:
    counts = samples.groupby([labels, *groups], sort=False, observed=True).nunique()
    single = counts[counts == 1]
    if single.empty:
        return
    names = ", ".join(str(col.name) for col in [labels, *groups])
    examples = ", ".join(str(key) for key in single.index[:4])
    warnings.append(
        f"Only one sample in {len(single)} of {len(counts)} groups by {names} "
        f"({examples}). More cells cannot estimate variation between samples."
    )


def _check_zero(
    cells: ad.AnnData, column: str, value: str, gene: str, sample: str | None
) -> str | None:
    """Test a user-supplied expectation without assuming a species or chromosome."""
    if gene not in cells.var_names:
        raise DataError(f"Expected-zero gene '{gene}' is not in .var_names")
    selected = target_values(cells, column) == value
    if not selected.any():
        raise DataError(f"No cells with '{column}' equal to '{value}' to check for '{gene}'")
    block = cells[selected.to_numpy(), [gene]].X
    values = block.toarray() if isinstance(block, _COMPRESSED) else np.asarray(block)
    detected = int(np.count_nonzero(values > 0))
    if not detected:
        return None
    reach = ""
    if sample:
        ids = target_values(cells, sample)[selected]
        affected = ids[values.ravel() > 0].nunique()
        reach = f" across {affected:,} of {ids.nunique():,} samples"
    return (
        f"Expected zero for {gene} with {column}={value}, found positive values in "
        f"{detected:,} of {int(selected.sum()):,} cells{reach}. Check annotations and mapping."
    )


def _profiles(cells: ad.AnnData, warnings: list[str]) -> int:
    keys = profile_ids(cells).dropna()
    duplicates = keys.duplicated()
    count = int(duplicates.sum())
    if count:
        warnings.append(
            f"{count:,} repeated nonempty expression profiles ({keys.index[duplicates][0]!r}). "
            "Check for copied cells across samples. Equal counts alone do not prove duplication."
        )
    return count


def inspect_cells(
    cells: ad.AnnData,
    config: Config,
    *,
    sample: str | None = None,
    batch: str | None = None,
    group_by: Sequence[str] = (),
    expect_zero: Sequence[tuple[str, str, str]] = (),
    profiles: bool = False,
) -> DataCheck:
    """Inspect an already selected set of cells without drawing another split."""
    labels = target_values(cells, config.data.target)
    warnings = identity_warnings(cells)
    duplicate_profiles = _profiles(cells, warnings) if profiles else None
    if labels.nunique() < 2:
        warnings.append(f"Only one value of {config.data.target!r} remains. Check the filters.")
    sample = sample or config.holdout.group_by
    if group_by and not sample:
        raise DataError("Give a sample column to count replicates within groups")
    if batch is None and config.batch_correction.batch_column in cells.obs:
        batch = config.batch_correction.batch_column
    if batch and batch != config.data.target:
        if batch not in cells.obs:
            raise DataError(f"Batch column '{batch}' is missing from .obs")
        if cells.obs[batch].isna().any():
            warnings.append(f"Missing labels in '{batch}'. Skipped the batch check.")
        else:
            _batch_warning(labels, cells.obs[batch].astype(str), warnings)
    depth = _depth(cells, warnings)
    n_samples: int | None = None
    depth_r: float | None = None
    if sample:
        samples = target_values(cells, sample)
        groups = [target_values(cells, name) for name in group_by]
        n_samples = int(samples.nunique())
        _replication(labels, samples, groups, warnings)
        depth_r = _sample_depth(labels, samples, depth, warnings)
    for column, value, gene in expect_zero:
        finding = _check_zero(cells, column, value, gene, sample)
        if finding:
            warnings.append(finding)
    for warning in warnings:
        logger.warning(warning)
    return DataCheck(
        cells.n_obs, cells.n_vars, n_samples, depth_r, tuple(warnings), duplicate_profiles
    )


def check(
    data: Config | str | Path | ad.AnnData,
    *,
    sample: str | None = None,
    batch: str | None = None,
    group_by: Sequence[str] = (),
    expect_zero: Sequence[tuple[str, str, str]] = (),
    profiles: bool = True,
) -> DataCheck:
    """Check a dataset without training, choosing a holdout or changing any values.

    Parameters
    ----------
    data
        File, AnnData or a configuration supplying the file, target and filters.
        By default the target is age. Count diagnostics use original counts
        even when the model uses a corrected layer.
    sample
        Sample identifier in .obs. Defaults to holdout.group_by. Without it
        the sample-level checks are skipped.
    batch
        Batch identifier. Defaults to the configured batch column if present.
    group_by
        Additional grouping columns for counting samples at each target value.
    profiles
        Check for repeated nonempty count profiles in bounded blocks.
    expect_zero
        Explicit (column, value, gene) triples for unexpected expression checks.
        For example, [("sex", "female", "Ppr-Y")] on the fly atlas.

    Returns
    -------
    DataCheck
        Sample counts, depth correlation when estimable and any warnings.
    """
    if isinstance(data, Config):
        config = data
    elif isinstance(data, ad.AnnData):
        config = Config()
    else:
        config = Config().with_overrides({"data.file": data})
    cells = with_groups(io.load(config, data if isinstance(data, ad.AnnData) else None), config)
    return inspect_cells(
        filter_cells(cells, config, "train"),
        config,
        sample=sample,
        batch=batch,
        group_by=group_by,
        expect_zero=expect_zero,
        profiles=profiles,
    )
