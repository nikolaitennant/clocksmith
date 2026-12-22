"""Choosing which genes a model sees."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import GeneConfig
from ..errors import DataError
from .io import GeneLists

LNC_PREFIX = "lnc"


def _in_list(var_names: pd.Index, genes: frozenset[str] | None) -> np.ndarray:
    """Which genes are in a list; all false when the list was never read."""
    if genes is None:
        return np.zeros(len(var_names), dtype=bool)
    return np.asarray(var_names.isin(genes))


def select_genes(
    var_names: pd.Index,
    config: GeneConfig,
    gene_lists: GeneLists | None = None,
    *,
    var: pd.DataFrame | None = None,
    max_genes: int | None = None,
    seed: int = 42,
) -> list[str]:
    """Apply the gene filters in ``config`` and return the surviving gene names.

    The result fixes both which genes are used and their order, and is stored
    with a trained model so evaluation data can be aligned to it.

    Parameters
    ----------
    var_names
        Gene names of the dataset, in file order.
    config
        Filter settings.
    gene_lists
        Autosomal and sex-chromosome gene sets; required by the filters that
        refer to them.
    var
        Gene annotations aligned to var_names for versioned biotype filters.
    max_genes
        Keep only the first ``max_genes`` genes after filtering and shuffling.
    seed
        Seeds the balanced sampling and the shuffle.
    """
    lists = gene_lists if gene_lists is not None else GeneLists()
    missing = sorted(name for name in config.needed_gene_lists if getattr(lists, name) is None)
    if missing:
        raise DataError(
            "These gene filters need "
            + " and ".join(f"genes.{name}_genes" for name in missing)
            + ": a file listing those genes, one name per line"
        )

    rng = np.random.default_rng(seed)
    is_lnc = var_names.str.startswith(LNC_PREFIX)
    is_sex = _in_list(var_names, lists.sex)
    is_autosomal = _in_list(var_names, lists.autosomal)

    if config.balance_autosomal_to_sex:
        keep = _sample(is_autosomal, int(is_sex.sum()), rng, "autosomal", "sex")
    elif config.balance_non_lnc_to_lnc:
        keep = _sample(~is_lnc, int(is_lnc.sum()), rng, "non-lncRNA", "lncRNA")
    else:
        keep = _removal_mask(config, is_sex, is_autosomal, is_lnc)

    if config.annotation:
        if var is None or not var.index.equals(var_names) or config.annotation not in var:
            raise DataError(f"Need aligned gene annotations in .var[{config.annotation!r}]")
        values = var[config.annotation]
        absent = set(config.types).difference(values.dropna().unique())
        if absent:
            raise DataError(f"Unrecognized annotation types {sorted(absent)}")
        keep &= values.isin(config.types).to_numpy()
    if config.include:
        keep &= var_names.isin(config.include)
    genes = var_names[keep].to_numpy()
    if not len(genes):
        raise DataError("The gene filters in this config remove every gene")
    if config.shuffle:
        if config.shuffle_seed is not None:
            rng = np.random.default_rng(config.shuffle_seed)
        genes = rng.permutation(genes)
    chosen: list[str] = genes[:max_genes].tolist()
    return chosen


def _removal_mask(
    config: GeneConfig, is_sex: np.ndarray, is_autosomal: np.ndarray, is_lnc: np.ndarray
) -> np.ndarray:
    """Return a mask of the genes left after every enabled removal filter."""
    keep = np.ones(len(is_lnc), dtype=bool)
    if config.remove_unaccounted:
        keep &= is_sex | is_autosomal
    if config.only_lnc:
        keep &= is_lnc
    if config.remove_lnc:
        keep &= ~is_lnc
    if config.remove_sex:
        keep &= ~is_sex
    if config.remove_autosomal:
        keep &= ~is_autosomal
    return keep


def _sample(
    pool: np.ndarray,
    size: int,
    rng: np.random.Generator,
    pool_name: str,
    target_name: str,
) -> np.ndarray:
    """Return a mask selecting ``size`` random genes out of the ``pool`` mask."""
    candidates = np.flatnonzero(pool)
    if size > len(candidates):
        raise DataError(
            f"Cannot balance: {size} {target_name} genes but only "
            f"{len(candidates)} {pool_name} genes to sample from"
        )
    mask = np.zeros(len(pool), dtype=bool)
    mask[rng.choice(candidates, size=size, replace=False)] = True
    return mask
