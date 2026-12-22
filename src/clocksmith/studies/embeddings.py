"""Paired sample-level comparisons of frozen cell representations and RNA counts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from .._version import __version__
from ..config import Task
from ..errors import DataError
from .combine import combine
from .folds import Fold, Groups, rotations
from .study import Study
from .transfer import TransferResult, compare_clocks


@dataclass(frozen=True)
class EmbeddingResult:
    """Paired test scores, per-sample predictions and reproducible input references."""

    scores: pd.DataFrame
    predictions: dict[str, TransferResult]
    manifest: dict[str, Any]


def _aligned(frame: pd.DataFrame, ids: pd.Index) -> np.ndarray:
    if not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique:
        raise DataError("Supply a nonempty embedding DataFrame with unique feature columns")
    if not frame.index.is_unique or set(frame.index) != set(ids):
        raise DataError("Embedding IDs must uniquely match every retained cell")
    try:
        matrix = frame.loc[ids].to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise DataError("Embedding coordinates must be numeric") from exc
    if not np.isfinite(matrix).all():
        raise DataError("Embedding coordinates must be finite")
    return matrix


def _representations(
    study: Study, embeddings: Mapping[str, pd.DataFrame], sample: str
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    cells = study.cells
    counts = sparse.csr_matrix(cells.X, dtype=float)
    if (
        not np.isfinite(counts.data).all()
        or (counts.data < 0).any()
        or (counts.data % 1 != 0).any()
    ):
        raise DataError("Use finite nonnegative integer counts for the shared RNA baseline")
    codes, names = pd.factorize(cells.obs[sample].astype(str), sort=True)
    group = sparse.csr_matrix(
        (np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(names), len(codes))
    )
    bulk = (group @ counts).toarray()
    depth = bulk.sum(axis=1, keepdims=True)
    if (depth <= 0).any():
        raise DataError("Each sample needs a positive library size")
    sizes = np.bincount(codes)[:, None]
    inputs = {
        "pseudobulk": pd.DataFrame(np.log1p(10000 * bulk / depth), index=names),
        "depth": pd.DataFrame(np.log1p(np.hstack([depth / sizes, sizes])), index=names),
    }
    hashes = {}
    for name, frame in inputs.items():
        digest = hashlib.sha256(json.dumps(names.tolist()).encode())
        if name == "pseudobulk":
            digest.update(json.dumps(cells.var_names.tolist()).encode())
        digest.update(np.ascontiguousarray(frame, dtype="<f8").data)
        hashes[name] = digest.hexdigest()
    for name, frame in embeddings.items():
        if not isinstance(name, str) or not name.strip() or name in inputs:
            raise DataError("Name each embedding and reserve pseudobulk and depth for controls")
        matrix = _aligned(frame, cells.obs_names)
        inputs[name] = pd.DataFrame((group @ matrix) / sizes, index=names)
        digest = hashlib.sha256(json.dumps(cells.obs_names.tolist()).encode())
        digest.update(np.ascontiguousarray(matrix, dtype="<f8").data)
        hashes[name] = digest.hexdigest()
    return inputs, hashes


def _predict(
    features: pd.DataFrame, labels: pd.Series, fold: Fold, task: Task, age: str, sample: str
) -> pd.DataFrame:
    tr, te = list(fold.train), list(fold.test)
    scaler = StandardScaler()
    train = scaler.fit_transform(features.loc[tr])
    test = scaler.transform(features.loc[te])
    table = pd.DataFrame(
        {sample: te, age: labels.loc[te].to_numpy(), "clocksmith_fold": fold.number},
        index=pd.Index(te, name="unit"),
    )
    if task == "classification":
        clf = LogisticRegression(max_iter=2000).fit(train, labels.loc[tr])
        table[["probability_" + str(x) for x in clf.classes_]] = clf.predict_proba(test)
    else:
        target = pd.to_numeric(labels.loc[tr]).to_numpy(dtype=float)
        table["predicted"] = Ridge(alpha=1.0).fit(train, target).predict(test)
    return combine([table], age)


def embedding_benchmark(
    study: Study,
    embeddings: Mapping[str, pd.DataFrame],
    *,
    provenance: Mapping[str, str],
    task: Task = "regression",
    folds: int | Groups | None = None,
    split_seed: int = 42,
    output: str | Path | None = None,
) -> EmbeddingResult:
    """Test externally frozen cell embeddings against pseudobulk and depth.

    Supply raw counts and a table per encoder indexed by retained cell ID.
    Give the checkpoint and training provenance for each. Only use encoders
    frozen independently of the evaluation data. Clocksmith cannot verify
    their training sets. Avoid joint embedding or fine-tuning on test cells.

    Each independent sample contributes one vector and one target. A linear
    model with fixed regularization uses training samples alone to estimate
    scaling and weights. Validation samples stay unused. Every method predicts
    the same held-out samples exactly once. These scores are exploratory.
    """
    if (
        not study.sample
        or study.aggregation
        or study.recipe != "raw"
        or study.units == "unspecified"
    ):
        raise DataError("Use unaggregated raw counts with sample IDs and declared age units")
    if (
        not embeddings
        or set(provenance) != set(embeddings)
        or any(not isinstance(x, str) or not x.strip() for x in provenance.values())
    ):
        raise DataError("Provide source and checkpoint provenance for each frozen embedding")
    splits = rotations(study, task, folds, split_seed)
    inputs, hashes = _representations(study, embeddings, study.sample)
    obs = study.cells.obs
    labels = (
        obs[study.age].astype(str).groupby(obs[study.sample].astype(str), observed=True).first()
    )
    predictions = {}
    for name, features in inputs.items():
        tables = [
            _predict(features, labels, fold, task, study.age, study.sample) for fold in splits
        ]
        source = (
            "Externally frozen, unverified · " + provenance[name]
            if name in embeddings
            else "RNA control · " + name
        )
        predictions[name] = TransferResult(
            pd.concat(tables, verify_integrity=True), study.age, study.units, study.sample, source
        )
    scores = compare_clocks(predictions, reference="pseudobulk", seed=split_seed)
    manifest = {
        "clocksmith": __version__,
        "labels_sha256": hashlib.sha256(labels.sort_index().to_json().encode()).hexdigest(),
        "task": task,
        "age": study.age,
        "units": study.units,
        "sample": study.sample,
        "folds": [asdict(fold) for fold in splits],
        "encoders": dict(provenance),
        "input_sha256": hashes,
        "dimensions": {k: v.shape[1] for k, v in inputs.items()},
        "split_seed": split_seed,
        "encoder_training_verified": False,
    }
    if output is not None:
        path = Path(output)
        path.mkdir(parents=True, exist_ok=True)
        record = path / "inputs.json"
        specification = json.dumps(manifest, indent=2, sort_keys=True)
        if record.exists():
            if record.read_text(encoding="utf8") != specification:
                raise DataError("Inputs or settings changed. Choose a new embedding output folder.")
        elif (path / "scores.csv").exists() or (path / "predictions.csv").exists():
            raise DataError("Results already exist here. Choose a new embedding output folder.")
        record.write_text(specification, encoding="utf8")
        scores.to_csv(path / "scores.csv", index_label="representation")
        combined = pd.concat(
            {k: v.predictions for k, v in predictions.items()}, names=["representation"]
        )
        combined.to_csv(path / "predictions.csv")
    return EmbeddingResult(scores, predictions, manifest)
