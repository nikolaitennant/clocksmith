"""From AnnData to model inputs.

Two steps, kept separate so that nothing learned from the data can leak
across the train/evaluation boundary:

* :func:`filter_cells` selects cells by the criteria in the config. It looks
  only at ``.obs`` and applies equally to any dataset.
* :class:`Preprocessor` is *fitted* on training cells (gene choice, class
  order, scaling statistics) and then applied unchanged to validation and
  evaluation cells. It is saved next to the model.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Self

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.model_selection import train_test_split

from ..config import Config, Task
from ..errors import DataError
from ..utils.sorting import natural_key
from ..utils.types import Matrix

logger = logging.getLogger(__name__)

SCVI_LAYER = "scvi_normalized"
MIXED_SEX = "mix"
MissingGenes = Literal["error", "zero"]


def _require_column(adata: ad.AnnData, column: str, purpose: str) -> pd.Series:
    if column not in adata.obs.columns:
        raise DataError(
            f"{purpose} needs an .obs column named '{column}'. Available: {list(adata.obs.columns)}"
        )
    values: pd.Series = adata.obs[column].astype(str)
    return values


def target_values(adata: ad.AnnData, target: str) -> pd.Series:
    """Return the target column as strings, refusing missing values."""
    if target not in adata.obs.columns:
        raise DataError(
            f"data.target is '{target}', which is not an .obs column. "
            f"Available: {list(adata.obs.columns)}"
        )
    missing = int(
        (adata.obs[target].isna() | adata.obs[target].astype(str).str.strip().eq("")).sum()
    )
    if missing:
        raise DataError(
            f"{missing} cells have no value for '{target}'. Remove them from the file "
            "or fill the value in before training."
        )
    values: pd.Series = adata.obs[target].astype(str)
    return values


def filter_cells(
    adata: ad.AnnData,
    config: Config,
    role: Literal["train", "eval"],
    held_out: np.ndarray | None = None,
) -> ad.AnnData:
    """Return the cells of ``adata`` that the config selects for ``role``.

    Parameters
    ----------
    adata
        The whole dataset.
    config
        Supplies the cell filters.
    role
        ``"train"`` keeps cells outside the held-out set, ``"eval"`` cells in
        it. It also decides which values a column-based split keeps, and
        ``data.max_cells`` subsamples training cells only.
    held_out
        Which cells of ``adata`` are held out; ``None`` applies the filters to
        every cell.
    """
    data = config.data
    keep = np.ones(adata.n_obs, dtype=bool)
    if held_out is not None:
        keep &= held_out if role == "eval" else ~held_out

    if data.sex != "all":
        sex = _require_column(adata, "sex", "Filtering by sex")
        keep &= sex.str.lower().eq(data.sex).fillna(False).to_numpy(dtype=bool)
    elif not data.include_mixed_sex and "sex" in adata.obs:
        mixed = adata.obs["sex"].astype("string").str.lower().eq(MIXED_SEX)
        keep &= ~mixed.fillna(False).to_numpy(dtype=bool)

    if data.cell_type != "all":
        cell_types = _require_column(adata, data.cell_type_column, "Filtering by cell type")
        matches = (cell_types.str.lower() == data.cell_type.lower()).to_numpy()
        if not matches.any():
            raise DataError(
                f"No cells with {data.cell_type_column} == '{data.cell_type}'. "
                f"Values present: {sorted(cell_types.unique())}"
            )
        keep &= matches

    for column, allowed in data.where.items():
        values = _require_column(adata, column, "data.where")
        matches = values.str.lower().isin([value.lower() for value in allowed]).to_numpy()
        if not matches.any():
            raise DataError(
                f"data.where: no cells with {column} in {allowed}. "
                f"Values present: {sorted(values.unique())[:20]}"
            )
        keep &= matches

    if data.split.method == "column":
        assert data.split.column is not None  # SplitConfig guarantees it
        wanted = data.split.train if role == "train" else data.split.test
        values = _require_column(adata, data.split.column, "A column split")
        keep &= values.str.lower().isin([value.lower() for value in wanted]).to_numpy()

    if not keep.any():
        raise DataError(f"The cell filters in this config leave no {role} cells")

    chosen = np.flatnonzero(keep)
    if role == "train" and data.max_cells is not None and data.max_cells < len(chosen):
        rng = np.random.default_rng(config.seed)
        chosen = np.sort(rng.choice(chosen, size=data.max_cells, replace=False))
    return adata[chosen]


def training_rows(cells: ad.AnnData, config: Config) -> tuple[np.ndarray, np.ndarray]:
    """Use the same training partition for fitting, batch correction and explanation."""
    labels = target_values(cells, config.data.target)
    holdout = config.holdout
    if not holdout.validation_groups:
        return train_validation_split(
            labels, config.training.validation_fraction, config.model.task, config.seed
        )
    assert holdout.group_by is not None
    groups = cells.obs[holdout.group_by].astype(str)
    missing = set(holdout.validation_groups) - set(groups)
    if missing or groups.isin(holdout.test_groups).any():
        raise DataError(
            f"Invalid fold after filtering. Missing validation groups: {sorted(missing)}"
        )
    mask = groups.isin(holdout.validation_groups).to_numpy()
    if mask.all():
        raise DataError("No training cells remain after reserving validation groups")
    if config.model.task == "classification" and set(labels[mask]) - set(labels[~mask]):
        raise DataError("The validation fold contains a class absent from training")
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def train_validation_split(
    labels: pd.Series, fraction: float, task: Task, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted ``(train, validation)`` positions, stratified for classification."""
    if task == "classification":
        counts = labels.astype(str).value_counts()
        if counts.min() < 2:
            raise DataError(
                f"'{counts.idxmin()}' has a single training cell. Every class needs at "
                "least two, one each for training and validation."
            )
    train, validation = train_test_split(
        np.arange(len(labels)),
        test_size=fraction,
        stratify=labels.astype(str) if task == "classification" else None,
        random_state=seed,
    )
    return np.sort(train), np.sort(validation)


def _class_order(labels: pd.Series) -> tuple[str, ...]:
    """Return the unique labels as strings, numerically ordered when they are all numbers."""
    return tuple(sorted(pd.unique(labels.astype(str)), key=natural_key))


def _highly_variable(adata: ad.AnnData, n_top_genes: int, layer: str | None) -> list[str]:
    """Names of the most variable genes, in their original order."""
    expression = adata.layers[layer] if layer else adata.X
    scratch = ad.AnnData(expression.copy(), var=pd.DataFrame(index=adata.var_names))
    # scVI already scaled the whole transcriptome to a fixed library size.
    # Normalising again after the gene filters would change those proportions.
    if layer != SCVI_LAYER:
        sc.pp.normalize_total(scratch, target_sum=1e4)
    sc.pp.log1p(scratch)
    sc.pp.highly_variable_genes(scratch, n_top_genes=n_top_genes)
    names: list[str] = scratch.var_names[scratch.var["highly_variable"]].tolist()
    return names


def _column_moments(x: Matrix, chunk: int = 20_000) -> tuple[np.ndarray, np.ndarray]:
    """Per-gene mean and standard deviation, without densifying sparse input.

    Sums are accumulated in float64 a block of cells at a time. In float32,
    which the expression matrix is stored in, they lose several digits once
    there are a few hundred thousand cells.
    """
    n_cells, n_genes = x.shape
    total = np.zeros(n_genes, dtype=np.float64)
    total_of_squares = np.zeros(n_genes, dtype=np.float64)
    for start in range(0, n_cells, chunk):
        block = x[start : start + chunk].astype(np.float64)
        squares = block.multiply(block) if sparse.issparse(block) else block * block
        total += np.asarray(block.sum(axis=0)).ravel()
        total_of_squares += np.asarray(squares.sum(axis=0)).ravel()
    mean = total / n_cells
    std = np.sqrt(np.clip(total_of_squares / n_cells - mean**2, 0.0, None))
    # Genes that do not vary are centred but left unscaled, as scikit-learn
    # does. The tolerance absorbs rounding in the subtraction above.
    std = np.where(std > 1e-6 * np.maximum(np.abs(mean), 1.0), std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def _as_csr(x: Any) -> sparse.csr_matrix:
    csr: sparse.csr_matrix = x.tocsr().astype(np.float32)
    return csr


@dataclass(frozen=True, eq=False)
class Preprocessor:
    """What was learned from the training cells about how to prepare inputs.

    Attributes
    ----------
    genes
        Input genes, in model order.
    task
        ``"classification"`` or ``"regression"``.
    target
        The ``.obs`` column being predicted.
    classes
        Class labels in output order; ``None`` for regression.
    layer
        ``.layers`` key to read expression from, or ``None`` for ``.X``.
    log1p
        Whether to apply ``log1p`` before scaling.
    mean, scale
        Per-gene statistics for standardisation, or ``None`` when inputs are
        used as they are.
    """

    genes: tuple[str, ...]
    task: Task
    target: str
    classes: tuple[str, ...] | None = None
    layer: str | None = None
    log1p: bool = False
    target_sum: float | None = None
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None

    @classmethod
    def fit(cls, adata: ad.AnnData, config: Config, genes: list[str]) -> Self:
        """Learn gene choice, class order and scaling from training cells.

        Parameters
        ----------
        adata
            Training cells only: validation and evaluation cells must not be
            in here.
        config
            The run configuration.
        genes
            Candidate genes from :func:`clocksmith.data.genes.select_genes`.
        """
        layer = SCVI_LAYER if config.data.batch_corrected else None
        if layer is not None and layer not in adata.layers:
            raise DataError(f"Batch-corrected data must have a '{layer}' layer")
        target = target_values(adata, config.data.target)

        if config.model.name == "ordinal":
            ages = pd.to_numeric(target, errors="coerce")
            if not np.isfinite(ages).all() or ages.nunique() != target.nunique():
                raise DataError("Ordinal targets require distinct numeric ages in one unit")
        if config.genes.highly_variable is not None:
            variable = set(_highly_variable(adata[:, genes], config.genes.highly_variable, layer))
            genes = [gene for gene in genes if gene in variable]

        task = config.model.task
        fitted = cls(
            genes=tuple(genes),
            task=task,
            target=config.data.target,
            classes=(
                tuple(sorted(target.unique(), key=float))
                if config.model.name == "ordinal"
                else _class_order(target)
                if task == "classification"
                else None
            ),
            layer=layer,
            log1p=config.normalize or config.target_sum is not None,
            target_sum=config.target_sum,
        )
        if not config.normalize:
            return fitted
        mean, scale = _column_moments(fitted._expression(adata))
        return replace(fitted, mean=mean, scale=scale)

    def _expression(self, adata: ad.AnnData, missing_genes: MissingGenes = "error") -> Matrix:
        if missing_genes not in ("error", "zero"):
            raise DataError("Choose 'error' or 'zero' for missing_genes")
        genes = pd.Index(self.genes)
        present = genes.isin(adata.var_names)
        complete = bool(present.all())
        if not complete:
            message = (
                f"{int((~present).sum())} of the model's {len(genes)} genes are not in "
                f"this dataset, e.g. {list(genes[~present][:5])}"
            )
            if missing_genes == "error":
                raise DataError(message)
            if not present.any():
                raise DataError("No matching genes. Check the gene identifiers before predicting.")
            logger.warning("%s; treating them as undetected", message)
        subset = adata if genes.equals(adata.var_names) else adata[:, list(genes[present])]
        x = subset.layers[self.layer] if self.layer else subset.X
        csr = _as_csr(x) if sparse.issparse(x) else None
        if not complete and not (csr.count_nonzero() if csr is not None else np.any(x)):
            raise DataError("All rows have no expression in the matching genes. Check the panel.")
        if csr is not None:
            if not complete:
                # Scatter the genes that exist into their columns; the rest stay empty.
                placed = sparse.csr_matrix(
                    (csr.data, np.flatnonzero(present)[csr.indices], csr.indptr),
                    shape=(csr.shape[0], len(genes)),
                )
                csr = placed
            if self.target_sum is not None:
                csr = csr.multiply(self._factors(csr)).tocsr()
            return csr.log1p() if self.log1p else csr
        if complete:
            dense = np.asarray(x, dtype=np.float32)
        else:
            dense = np.zeros((adata.n_obs, len(genes)), dtype=np.float32)
            dense[:, present] = np.asarray(x, dtype=np.float32)
        if self.target_sum is not None:
            dense = dense * self._factors(dense)
        return np.log1p(dense) if self.log1p else dense

    def _factors(self, matrix: Matrix) -> np.ndarray:
        """Normalize only the model genes so unrelated query genes cannot change the scale."""
        assert self.target_sum is not None
        values = matrix.data if sparse.issparse(matrix) else matrix
        if not np.isfinite(values).all() or (values < 0).any():
            raise DataError("Count normalization requires finite nonnegative expression")
        depth = np.asarray(matrix.sum(axis=1), dtype=np.float64).reshape(-1, 1)
        return np.divide(self.target_sum, depth, out=np.zeros_like(depth), where=depth > 0).astype(
            np.float32
        )

    def features(self, adata: ad.AnnData, missing_genes: MissingGenes = "error") -> Matrix:
        """Expression matrix for the model's genes, scaled if the model expects it.

        Stays sparse when the input is sparse and no scaling is applied.

        Parameters
        ----------
        adata
            Cells to prepare. Genes may be in any order.
        missing_genes
            What to do when the dataset lacks genes the model was trained on:
            ``"error"`` refuses, ``"zero"`` treats them as not detected.
        """
        x = self._expression(adata, missing_genes)
        if self.mean is None:
            return x
        dense = x.toarray() if sparse.issparse(x) else x
        scaled: np.ndarray = (dense - self.mean) / self.scale
        return scaled

    def labels(self, adata: ad.AnnData) -> np.ndarray:
        """Class indices (classification) or float targets (regression)."""
        values = target_values(adata, self.target)
        if self.classes is None:
            numbers = pd.to_numeric(values, errors="coerce")
            if numbers.isna().any():
                examples = sorted(set(values[numbers.isna()]))[:5]
                raise DataError(
                    f"Regression needs a numeric target, but '{self.target}' has values "
                    f"like {examples}. Use model.task: classification for categories."
                )
            return numbers.to_numpy(dtype=np.float32)
        index = pd.Index(self.classes).get_indexer(pd.Index(values))
        if (index < 0).any():
            unseen = sorted(set(values[index < 0]))
            raise DataError(
                f"'{self.target}' has values the model was not trained on: {unseen}. "
                f"Trained classes: {list(self.classes)}. "
                "Use `clocksmith predict` to score cells without comparing to labels."
            )
        return index.astype(np.int64)

    def save(self, path: Path) -> None:
        """Write to a JSON file."""
        state = asdict(self)
        for name in ("mean", "scale"):
            if state[name] is not None:
                state[name] = state[name].tolist()
        path.write_text(json.dumps(state), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read a file written by :meth:`save`."""
        state = json.loads(path.read_text(encoding="utf-8"))
        state["genes"] = tuple(state["genes"])
        if state["classes"] is not None:
            state["classes"] = tuple(state["classes"])
        for name in ("mean", "scale"):
            if state[name] is not None:
                state[name] = np.asarray(state[name], dtype=np.float32)
        return cls(**state)
