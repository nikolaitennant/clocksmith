"""Compare fixed aggregation strategies with one training loss per independent sample."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression, Ridge

from ..config import Task
from ..errors import DataError
from ..utils.openmp import refuse_openmp_clash
from .combine import combine
from .folds import Fold, Groups, rotations
from .study import Study
from .transfer import TransferResult, compare_clocks

_METHODS = ("pseudobulk", "mean", "attention")


@dataclass(frozen=True)
class PoolingResult:
    """Sample predictions, paired summary and the exact selection record for each test fold."""

    predictions: dict[str, TransferResult]
    scores: pd.DataFrame
    selection: pd.DataFrame


def _bags(study: Study, ids: list[str], cap: int, seed: int) -> tuple[Any, np.ndarray, np.ndarray]:
    x = sparse.csr_matrix(study.cells.X, dtype=np.float32)
    if not np.isfinite(x.data).all() or (x.data < 0).any() or (x.data != np.floor(x.data)).any():
        raise DataError("Pooling requires finite raw counts")
    keys = study.cells.obs[study.sample].astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    keep = []
    for name in ids:
        indexes = np.flatnonzero(keys == name)
        if len(indexes) > cap:
            indexes = np.sort(rng.choice(indexes, cap, replace=False))
        keep.append(indexes)
    size = np.array([len(indexes) for indexes in keep])
    rows = np.concatenate(keep)
    data = x[rows]
    totals = np.asarray(data.sum(axis=1)).ravel()
    if np.any(totals <= 0):
        raise DataError("Exclude empty cells before pooling")
    bulk = np.vstack([np.asarray(x[indexes].sum(axis=0)).ravel() for indexes in keep])
    bulk = np.log1p(1e4 * bulk / bulk.sum(axis=1, keepdims=True))
    logs = data.multiply((1e4 / totals)[:, None]).tocsr().log1p()
    return logs, bulk, size


def _features(
    logs: Any, sizes: np.ndarray, n_train: int, n_genes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    segment = logs[: sizes[:n_train].sum()]
    variance = (
        np.asarray(segment.power(2).mean(0)).ravel() - np.asarray(segment.mean(0)).ravel() ** 2
    )
    genes = np.argsort(-variance, kind="stable")[:n_genes]
    samples = np.zeros((len(sizes), sizes.max(), len(genes)), dtype=np.float32)
    mask = np.arange(sizes.max())[None, :] < sizes[:, None]
    samples[mask] = logs[:, genes].toarray()
    return samples, mask, genes


@dataclass(frozen=True)
class _Design:
    train: int
    validation: int
    outputs: int
    width: int
    epochs: int
    device: str
    seed: int


def _network(
    samples: np.ndarray, mask: np.ndarray, labels: np.ndarray, design: _Design, attention: bool
) -> tuple[np.ndarray, int]:
    refuse_openmp_clash(loading="torch", loaded="xgboost")
    import torch
    from torch import nn

    from ..utils.device import resolve_device

    device = resolve_device(design.device)
    x = torch.as_tensor(samples, device=device)
    present = torch.as_tensor(mask, device=device)
    regression = design.outputs == 1
    dtype = torch.float32 if regression else torch.long
    y = torch.as_tensor(labels, dtype=dtype, device=device)
    n = design.train
    end = n + design.validation
    torch.manual_seed(design.seed)
    encoder = nn.Sequential(nn.Linear(samples.shape[2], 2 * design.width), nn.GLU(dim=-1))
    head = nn.Linear(design.width, design.outputs)
    scorer = nn.Linear(design.width, 1, bias=False)
    modules = nn.ModuleList([encoder, head, scorer]).to(device)
    opt = torch.optim.AdamW(modules.parameters(), lr=0.005)
    loss = nn.MSELoss() if regression else nn.CrossEntropyLoss()

    def read(first: int, last: int) -> torch.Tensor:
        z = encoder(x[first:last])
        logits = scorer(z).squeeze(-1) if attention else torch.zeros_like(z[..., 0])
        weight = logits.masked_fill(~present[first:last], -torch.inf).softmax(dim=1)
        output: torch.Tensor = head((weight[:, :, None] * z).sum(dim=1))
        return output[:, 0] if regression else output

    best = np.inf
    choice = 0
    state = {}
    for epoch in range(design.epochs):
        opt.zero_grad()
        loss(read(0, n), y[:n]).backward()
        opt.step()
        with torch.no_grad():
            value = float(loss(read(n, end), y[n:end]))
            if value < best:
                best = value
                choice = epoch + 1
                state = {k: v.detach().clone() for k, v in modules.state_dict().items()}
    if not state:
        raise DataError("Pooling failed to produce finite validation scores")
    modules.load_state_dict(state)
    with torch.no_grad():
        result = read(end, len(samples))
        if not regression:
            result = result.softmax(dim=1)
        return result.cpu().numpy(), choice


def _fit(
    study: Study, fold: Fold, classes: list[str], cap: int, genes: int, design: _Design
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    ids = [*fold.train, *fold.validation, *fold.test]
    obs = study.cells.obs
    sample = str(study.sample)
    age = obs[study.age].astype(str).groupby(obs[sample].astype(str)).first().loc[ids]
    logs, bulk, sizes = _bags(study, ids, cap, design.seed)
    x, mask, columns = _features(logs, sizes, design.train, genes)
    train = design.train
    end = train + design.validation
    xx = bulk[:, columns]
    if classes:
        y = np.array([classes.index(a) for a in age])
        clf = LogisticRegression(max_iter=2000).fit(xx[:train], y[:train])
        baseline = clf.predict_proba(xx[end:])
    else:
        y = age.to_numpy(dtype=float)
        center, scale = y[:train].mean(), y[:train].std()
        if not scale:
            raise DataError("Each training fold requires at least two distinct ages")
        y = (y - center) / scale
        baseline = Ridge(alpha=1.0).fit(xx[:train], y[:train]).predict(xx[end:])
    output: dict[str, pd.DataFrame] = {}
    record: dict[str, Any] = {
        "fold": fold.number,
        "seed": design.seed,
        "train": list(fold.train),
        "validation": list(fold.validation),
        "test": list(fold.test),
        "features": list(study.cells.var_names[columns]),
        "cells_per_sample": dict(zip(ids, sizes.tolist(), strict=True)),
    }
    for method in _METHODS:
        values = baseline
        if method != "pseudobulk":
            values, record[method + "_epoch"] = _network(x, mask, y, design, method == "attention")
        df = pd.DataFrame(
            {
                sample: fold.test,
                study.age: age.iloc[end:].to_numpy(),
                "fold": fold.number,
                "n_cells": sizes[end:],
            },
            index=pd.Index(fold.test, name="unit"),
        )
        if classes:
            df[["probability_" + c for c in classes]] = values
        else:
            df["predicted"] = values * scale + center
        output[method] = df
    return output, record


def pooling_benchmark(
    study: Study,
    *,
    task: Task = "classification",
    folds: int | Groups | None = None,
    seeds: Sequence[int] = (42,),
    max_cells: int = 256,
    equal_cells: bool = False,
    genes: int = 256,
    width: int = 32,
    epochs: int = 40,
    device: str = "auto",
    output: str | Path | None = None,
) -> PoolingResult:
    """Test pseudobulk, mean pooling and learned attention on the same independent units.

    Use a raw-count study with complete sample labels and known age units. Each
    sample contributes one training loss. Each seed caps the number of cells per
    sample without replacement. Set equal_cells=True to require exactly max_cells
    from every sample. Smaller samples raise an error before training, so the
    cohort cannot change silently. Compute log counts per 10,000, select high-variance
    genes in training cells and fit a gated cell encoder with either uniform or
    learned weights. The linear baseline uses log-normalized summed counts. Choose
    neural epochs on validation subjects alone. Average predictions across seeds.
    Returned scores compare sample-level predictions against pseudobulk. This
    experiment does not select or export a final deployment model.
    """
    if (
        not study.sample
        or study.recipe != "raw"
        or study.aggregation
        or study.units == "unspecified"
    ):
        raise DataError("Use unaggregated raw counts, sample IDs and known age units for pooling")
    if task not in ("classification", "regression") or min(max_cells, genes, width, epochs) < 1:
        raise DataError("Choose a prediction task and positive pooling parameters")
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise DataError("Choose distinct nonnegative pooling seeds")
    if equal_cells:
        sizes = study.cells.obs[study.sample].astype(str).value_counts()
        if sizes.min() < max_cells:
            raise DataError(
                f"{int((sizes < max_cells).sum())} samples have fewer than {max_cells} cells. "
                f"Use max_cells <= {sizes.min()} or review eligibility before fitting."
            )
    splits = rotations(study, task, folds, seeds[0])
    classes = (
        sorted(set(study.cells.obs[study.age].astype(str))) if task == "classification" else []
    )
    records = []
    predictions: dict[str, list[pd.DataFrame]] = {name: [] for name in _METHODS}
    for fold in splits:
        fits = []
        for seed in seeds:
            design = _Design(
                len(fold.train),
                len(fold.validation),
                len(classes) or 1,
                width,
                epochs,
                device,
                seed,
            )
            tables, record = _fit(study, fold, classes, max_cells, genes, design)
            fits.append(tables)
            records.append(record)
        for name in _METHODS:
            predictions[name].append(combine([t[name] for t in fits], study.age))
    results = {
        k: TransferResult(
            pd.concat(t, verify_integrity=True),
            study.age,
            study.units,
            study.sample,
            f"Grouped pooling experiment · {k}",
        )
        for k, t in predictions.items()
    }
    scores = compare_clocks(results, reference="pseudobulk")
    if output is not None:
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        scores.to_csv(folder / "pooling.csv")
        for key, result in results.items():
            result.predictions.to_csv(folder / f"{key}.csv")
        plan = {
            "epochs": epochs,
            "max_cells": max_cells,
            "equal_cells": equal_cells,
            "genes": genes,
            "width": width,
            "task": task,
            "units": study.units,
            "sample": study.sample,
            "seeds": list(seeds),
            "folds": records,
        }
        (folder / "selection.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
    return PoolingResult(results, scores, pd.DataFrame(records))
