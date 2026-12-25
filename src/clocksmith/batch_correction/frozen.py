"""Deterministic scVI mean-latent decoder for inference without scvi-tools."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, cast

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import softmax

from ..data.prepare import SCVI_LAYER
from ..data.quality import require_ids
from ..errors import DataError

TRANSFORM = "scvi-transform.npz"
STAMP = "clocksmith_scvi_transform"
METHOD = "mean-latent-batch-average-v1"


def fingerprint(path: Path) -> str:
    """Identify the numerical transform used in the corrected layer."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _linear(layer: Any, norm: Any = None) -> tuple[np.ndarray, np.ndarray]:
    """Fold batch normalization into an affine map using fitted population statistics."""
    weight = layer.weight.detach().cpu().numpy()
    bias = layer.bias.detach().cpu().numpy()
    if norm is not None:
        scale = norm.weight.detach().cpu().numpy() / np.sqrt(
            norm.running_var.detach().cpu().numpy() + norm.eps
        )
        weight = weight * scale[:, None]
        bias = (
            bias - norm.running_mean.detach().cpu().numpy()
        ) * scale + norm.bias.detach().cpu().numpy()
    return weight.T.copy(), bias.copy()


def _dense(x: Any) -> np.ndarray:
    return np.asarray(cast(Any, x).toarray() if sparse.issparse(x) else x, dtype=np.float32)


def freeze_scvi(
    model: Any, genes: pd.Index, batches: int, size: float, probe: Any, path: Path
) -> None:
    """Export just numeric affine maps, checking parity against the fitted native decoder."""
    import torch
    from torch import nn

    vae = model.module.eval()
    if vae.encode_covariates or vae.latent_distribution != "normal" or not vae.log_variational:
        raise DataError("Portable scVI requires a batch-independent Gaussian encoder")
    encoder, decoder = vae.z_encoder, vae.decoder
    stacks = [encoder.encoder.fc_layers, decoder.px_decoder.fc_layers]
    arrays = {
        "genes": np.asarray(genes, dtype=str),
        "method": np.asarray(METHOD),
        "batches": np.asarray(batches),
        "size": np.asarray(size),
        "depth": np.asarray([len(stack) for stack in stacks]),
    }
    for prefix, stack in zip(("e", "d"), stacks, strict=True):
        for i, block in enumerate(stack):
            if not (
                isinstance(block[0], nn.Linear)
                and isinstance(block[1], nn.BatchNorm1d)
                and block[2] is None
                and isinstance(block[3], nn.ReLU)
            ):
                raise DataError(
                    "Unsupported scVI hidden block. Refusing to export an approximation."
                )
            arrays[f"{prefix}{i}w"], arrays[f"{prefix}{i}b"] = _linear(block[0], block[1])
    arrays["zw"], arrays["zb"] = _linear(encoder.mean_encoder)
    arrays["ow"], arrays["ob"] = _linear(decoder.px_scale_decoder[0])
    # No batch labels, sample names, expression profiles, registries or pickle files.
    x = _dense(probe)
    with torch.inference_mode():
        counts = torch.from_numpy(x).to(next(vae.parameters()).device)
        latent = encoder.mean_encoder(encoder.encoder(torch.log1p(counts)))
        library = torch.zeros((len(x), 1), device=counts.device)
        scales = [
            decoder(vae.dispersion, latent, library, torch.full_like(library, i, dtype=torch.long))[
                0
            ]
            for i in range(batches)
        ]
        expected = (torch.stack(scales).mean(0) * size).cpu().numpy()
    actual = _decode(x, arrays)
    if not np.allclose(actual, expected, rtol=5e-4, atol=1e-4):
        raise DataError("Frozen scVI decoder disagrees with its native model on training controls")
    np.savez(path, **cast(dict[str, Any], arrays))


def _decode(x: np.ndarray, arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Decode the posterior mean once for each training batch with equal weights."""
    enc, dec = arrays["depth"]
    z = np.log1p(x)
    for i in range(enc):
        z = np.maximum(z @ arrays[f"e{i}w"] + arrays[f"e{i}b"], 0)
    z = z @ arrays["zw"] + arrays["zb"]
    batches = int(arrays["batches"])
    values = np.zeros_like(x)
    for batch in range(batches):
        hidden = z
        for i in range(dec):
            w = arrays[f"d{i}w"]
            width = hidden.shape[1]
            layer = hidden @ w[:width] + arrays[f"d{i}b"]
            if w.shape[0] != width:
                if w.shape[0] != width + batches:
                    raise DataError("Unexpected scVI decoder batch embedding")
                layer += w[width + batch]
            hidden = np.maximum(layer, 0)
        values += softmax(hidden @ arrays["ow"] + arrays["ob"], axis=1)
    return values * (float(arrays["size"]) / batches)


def required_genes(folder: Path) -> list[str]:
    """Read the complete encoder feature set, including genes filtered by the clock."""
    path = folder / TRANSFORM
    if not path.is_file():
        raise DataError(
            "No frozen scVI transform. Refit correction and clock with portable enabled."
        )
    with np.load(path, allow_pickle=False) as stored:
        if str(stored["method"]) != METHOD:
            raise DataError("Unsupported scVI transform format")
        return list(map(str, stored["genes"]))


def transform_counts(folder: Path, cells: ad.AnnData) -> ad.AnnData:
    """Apply a frozen transform to aligned raw counts without changing the caller's data."""
    require_ids(cells)
    genes = required_genes(folder)
    missing = pd.Index(genes).difference(cells.var_names)
    if len(missing):
        raise DataError(
            f"Frozen scVI needs all encoder genes. Missing {len(missing)}, including {missing[0]}"
        )
    with np.load(folder / TRANSFORM, allow_pickle=False) as source:
        arrays = {k: source[k] for k in source.files if k != "genes"}
    selected = cells[:, genes]
    x = selected.X
    if x is None or cells.n_obs == 0:
        raise DataError("Frozen scVI requires a nonempty raw count matrix")
    corrected = np.empty(selected.shape, dtype=np.float32)
    for start in range(0, len(cells), 1024):
        rows = slice(start, start + 1024)
        data = _dense(x[rows])
        if not np.isfinite(data).all() or (data < 0).any() or (data != np.floor(data)).any():
            raise DataError("Frozen scVI requires finite nonnegative integer raw counts")
        corrected[rows] = _decode(data, arrays)
    if not np.isfinite(corrected).all():
        raise DataError("Nonfinite frozen scVI expression")
    return ad.AnnData(
        x, obs=selected.obs.copy(), var=selected.var.copy(), layers={SCVI_LAYER: corrected}
    )
