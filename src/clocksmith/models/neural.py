"""The CNN and MLP behind the common model interface."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Self, cast

import numpy as np
import torch
from torch import nn

from ..config import Config, Task
from ..utils.device import resolve_device
from ..utils.openmp import refuse_openmp_clash
from ..utils.types import Matrix
from . import training
from .files import SHAPE_FILE, WEIGHTS_FILE
from .history import History
from .networks import CNN, MLP, GeneCNN


def build_network(config: Config, n_genes: int, n_outputs: int) -> nn.Module:
    """Instantiate the network named in the config."""
    refuse_openmp_clash(loading="torch", loaded="xgboost")
    if config.model.name == "custom_torch":
        from .extensions import construct

        network: nn.Module = construct(config, n_genes=n_genes, n_outputs=n_outputs)
        cast(Any, network).n_genes = n_genes
        cast(Any, network).n_outputs = n_outputs
        return network
    if config.model.name == "cnn":
        return CNN(n_genes, n_outputs, **dataclasses.asdict(config.cnn))
    if config.model.name == "gene_cnn":
        return GeneCNN(n_genes, n_outputs, **dataclasses.asdict(config.gene_cnn))
    return MLP(
        n_genes, n_outputs, gated=config.model.name == "gated_mlp", **dataclasses.asdict(config.mlp)
    )


class NeuralModel:
    """A network together with how it is trained and where it runs."""

    def __init__(self, network: nn.Module, config: Config) -> None:
        self.network = network
        self.task: Task = config.model.task
        self.device = resolve_device(config.device)
        self._settings = config.training
        self._seed = config.seed

    @classmethod
    def from_config(cls, config: Config, n_genes: int, n_classes: int | None) -> Self:
        torch.manual_seed(config.seed)
        return cls(build_network(config, n_genes, n_classes or 1), config)

    def fit(
        self, x_train: Matrix, y_train: np.ndarray, x_val: Matrix, y_val: np.ndarray
    ) -> History:
        return training.fit(
            self.network,
            x_train,
            y_train,
            x_val,
            y_val,
            task=self.task,
            settings=self._settings,
            seed=self._seed,
            device=self.device,
        )

    def predict(self, x: Matrix) -> np.ndarray:
        return training.predict(self.network, x, task=self.task, device=self.device)

    def save(self, directory: Path) -> None:
        state = {name: tensor.cpu() for name, tensor in self.network.state_dict().items()}
        torch.save(state, directory / WEIGHTS_FILE)
        shape = {"n_genes": self.network.n_genes, "n_outputs": self.network.n_outputs}
        (directory / SHAPE_FILE).write_text(json.dumps(shape), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, config: Config) -> Self:
        shape = json.loads((directory / SHAPE_FILE).read_text(encoding="utf-8"))
        network = build_network(config, shape["n_genes"], shape["n_outputs"])
        state = torch.load(directory / WEIGHTS_FILE, map_location="cpu", weights_only=True)
        network.load_state_dict(state)
        return cls(network, config)
