"""The record of a model's training, kept apart from PyTorch so any model can return one."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class History:
    """Per-epoch (or per-round) metrics, plus which epoch the returned weights come from."""

    metrics: dict[str, list[float]] = field(default_factory=dict)
    best_epoch: int = 0

    def log(self, **values: float) -> None:
        """Append one epoch's values."""
        for name, value in values.items():
            self.metrics.setdefault(name, []).append(value)

    @property
    def best_val_loss(self) -> float:
        """Validation loss at the best epoch."""
        return self.metrics["val_loss"][self.best_epoch - 1]

    @property
    def epochs_run(self) -> int:
        """Number of epochs trained before stopping."""
        return len(self.metrics.get("loss", []))
