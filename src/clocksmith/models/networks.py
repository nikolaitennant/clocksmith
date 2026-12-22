"""Neural network architectures.

The networks take a dense expression matrix of shape ``(n_cells, n_genes)``
and return raw outputs: class logits for classification, a single value per
cell for regression. Softmax is left to the loss and to prediction code.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from ..errors import ConfigError

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "elu": nn.ELU,
    "selu": nn.SELU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
}

# Keras' BatchNormalization defaults (momentum 0.99, epsilon 1e-3), matching the
# archived Keras implementation used by the timeflies preset.
_BN_MOMENTUM = 0.01
_BN_EPS = 1e-3


def _activation(name: str) -> nn.Module:
    try:
        return _ACTIVATIONS[name.lower()]()
    except KeyError:
        known = ", ".join(sorted(_ACTIVATIONS))
        raise ConfigError(f"Unknown activation {name!r}; expected one of: {known}") from None


def _dense_head(
    width: int, units: Sequence[int], n_outputs: int, activation: str, dropout: float
) -> list[nn.Module]:
    """Fully connected layers, each with activation and dropout, then the output layer."""
    layers: list[nn.Module] = []
    for size in units:
        layers += [nn.Linear(width, size), _activation(activation), nn.Dropout(dropout)]
        width = size
    layers.append(nn.Linear(width, n_outputs))
    return layers


@torch.no_grad()
def _flat_width(features: nn.Module, shape: tuple[int, ...]) -> int:
    """Width of ``features``' output for one input of ``shape``, once flattened."""
    was_training = features.training
    features.eval()
    width = int(features(torch.zeros(1, *shape)).flatten(1).shape[1])
    features.train(was_training)
    return width


def _init_glorot(module: nn.Module) -> None:
    """Glorot-uniform weights and zero biases, Keras' defaults."""
    if isinstance(module, nn.Linear | nn.Conv1d):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class CNN(nn.Module):
    """The 1D CNN of TimeFlies, the fly-head clock of Tennant et al. (2026).

    Genes are the input *channels* and the sequence axis has length one, so
    each cell enters the first convolution as a ``(n_genes, 1)`` signal. With
    ``"same"`` padding only the centre tap of each kernel ever sees data, which
    makes a convolution block equivalent to a linear layer followed by batch
    normalisation and ReLU. The layout is kept as published so that reported
    results can be reproduced.

    Parameters
    ----------
    n_genes
        Number of input genes.
    n_outputs
        Number of classes, or ``1`` for regression.
    filters, kernel_sizes, strides, paddings
        One entry per convolution block. ``paddings`` entries are ``"same"``
        or ``"valid"``.
    pool_sizes, pool_strides
        One entry per block; a pool size of ``None`` skips pooling in that
        block.
    dense_units
        Widths of the fully connected layers after the convolution blocks.
    dropout
        Dropout probability applied after every fully connected layer.
    activation
        Activation used in the fully connected layers.
    """

    def __init__(
        self,
        n_genes: int,
        n_outputs: int,
        *,
        filters: Sequence[int] = (32,),
        kernel_sizes: Sequence[int] = (3,),
        strides: Sequence[int] = (1,),
        paddings: Sequence[str] = ("same",),
        pool_sizes: Sequence[int | None] = (2,),
        pool_strides: Sequence[int | None] = (2,),
        dense_units: Sequence[int] = (128,),
        dropout: float = 0.5,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        per_block = (kernel_sizes, strides, paddings, pool_sizes, pool_strides)
        if any(len(values) != len(filters) for values in per_block):
            raise ConfigError(
                "filters, kernel_sizes, strides, paddings, pool_sizes and "
                "pool_strides must all have one entry per convolution block"
            )

        blocks: list[nn.Module] = []
        in_channels = n_genes
        for out_channels, kernel, stride, padding, pool, pool_stride in zip(
            filters, *per_block, strict=True
        ):
            if padding == "same" and stride != 1:
                raise ConfigError("'same' padding requires a stride of 1")
            blocks += [
                nn.Conv1d(in_channels, out_channels, kernel, stride=stride, padding=padding),
                nn.BatchNorm1d(out_channels, eps=_BN_EPS, momentum=_BN_MOMENTUM),
                nn.ReLU(),
            ]
            if pool is not None:
                # ceil_mode reproduces Keras' "same" pooling output length.
                blocks.append(nn.MaxPool1d(pool, stride=pool_stride, ceil_mode=True))
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)

        width = _flat_width(self.features, (n_genes, 1))
        self.head = nn.Sequential(
            nn.Flatten(), *_dense_head(width, dense_units, n_outputs, activation, dropout)
        )

        self.n_genes = n_genes
        self.n_outputs = n_outputs
        self.apply(_init_glorot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = self.head(self.features(x.unsqueeze(-1)))
        return output


class GeneCNN(nn.Module):
    """A CNN that convolves along the gene axis.

    Each cell is a one-channel signal of length ``n_genes``, so a kernel spans
    a window of neighbouring genes and its weights are shared along the whole
    transcriptome. Unlike :class:`CNN`, the result depends on gene order: the
    architecture assumes that neighbouring genes are related. With genes in
    an arbitrary order (alphabetical, say) that assumption is false, which
    makes this model a useful control; with genes ordered by genomic position
    it becomes a test of whether local chromosomal context carries signal.

    Parameters
    ----------
    n_genes
        Number of input genes.
    n_outputs
        Number of classes, or ``1`` for regression.
    filters, kernel_sizes, pool_sizes
        One entry per convolution block. Each block is a ``"same"``-padded
        convolution, batch normalisation, ReLU and max pooling, so the gene
        axis shrinks by the pool size at every block.
    dense_units
        Widths of the fully connected layers after the convolution blocks.
    dropout
        Dropout probability applied after every fully connected layer.
    activation
        Activation used in the fully connected layers.
    """

    def __init__(
        self,
        n_genes: int,
        n_outputs: int,
        *,
        filters: Sequence[int] = (16, 32, 64),
        kernel_sizes: Sequence[int] = (9, 9, 9),
        pool_sizes: Sequence[int] = (4, 4, 4),
        dense_units: Sequence[int] = (128,),
        dropout: float = 0.5,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        if not len(filters) == len(kernel_sizes) == len(pool_sizes):
            raise ConfigError(
                "filters, kernel_sizes and pool_sizes must have one entry per convolution block"
            )

        blocks: list[nn.Module] = []
        in_channels = 1
        for out_channels, kernel, pool in zip(filters, kernel_sizes, pool_sizes, strict=True):
            blocks += [
                nn.Conv1d(in_channels, out_channels, kernel, padding="same"),
                nn.BatchNorm1d(out_channels, eps=_BN_EPS, momentum=_BN_MOMENTUM),
                nn.ReLU(),
                nn.MaxPool1d(pool, ceil_mode=True),
            ]
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)

        # Flattened, not globally pooled: which gene a feature came from matters.
        width = _flat_width(self.features, (1, n_genes))
        self.head = nn.Sequential(
            nn.Flatten(), *_dense_head(width, dense_units, n_outputs, activation, dropout)
        )

        self.n_genes = n_genes
        self.n_outputs = n_outputs
        self.apply(_init_glorot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features: torch.Tensor = self.features(x.unsqueeze(1))
        output: torch.Tensor = self.head(features)
        return output


class MLP(nn.Module):
    """A fully connected network with dropout after every hidden layer.

    Parameters
    ----------
    n_genes
        Number of input genes.
    n_outputs
        Number of classes, or ``1`` for regression.
    hidden_layers
        Width of each hidden layer.
    dropout
        Dropout probability applied after every hidden layer.
    activation
        Hidden-layer activation.
    gated
        Apply a gated linear unit to the even-width first projection.
    """

    def __init__(
        self,
        n_genes: int,
        n_outputs: int,
        *,
        hidden_layers: Sequence[int] = (512, 256, 128),
        dropout: float = 0.2,
        activation: str = "relu",
        gated: bool = False,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = n_genes
        if gated:
            # The two halves are the projected features and their sigmoid gates.
            projection = hidden_layers[0]
            layers = [nn.Linear(width, projection), nn.GLU(dim=1), nn.Dropout(dropout)]
            width = projection // 2
            hidden_layers = hidden_layers[1:]
        self.layers = nn.Sequential(
            *layers, *_dense_head(width, hidden_layers, n_outputs, activation, dropout)
        )

        self.n_genes = n_genes
        self.n_outputs = n_outputs
        self.apply(_init_glorot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = self.layers(x)
        return output
