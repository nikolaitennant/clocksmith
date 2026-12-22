"""Choosing the device PyTorch runs on."""

from __future__ import annotations

import torch

from ..errors import ConfigError


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Return the device to train on.

    ``"auto"`` picks, in order: an NVIDIA GPU, or an AMD GPU with PyTorch's
    ROCm build (both appear as ``cuda``); an Intel GPU (``xpu``); Apple
    silicon (``mps``); the CPU. Any other value is passed to
    :class:`torch.device` and checked for availability, so a config asking for
    a GPU that is not there fails here instead of halfway through training.
    """
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _xpu_available():
            return torch.device("xpu")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    try:
        resolved = torch.device(device)
    except RuntimeError:
        raise ConfigError(f"device: {device!r} is not a device PyTorch knows") from None
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ConfigError("device: 'cuda' was requested but this PyTorch build cannot use it")
    if resolved.type == "mps" and not torch.backends.mps.is_available():
        raise ConfigError("device: 'mps' was requested but is not available on this machine")
    if resolved.type == "xpu" and not _xpu_available():
        raise ConfigError("device: 'xpu' was requested but no Intel GPU is available")
    return resolved


def _xpu_available() -> bool:
    """Whether PyTorch can use an Intel GPU; older releases lack the backend."""
    xpu = getattr(torch, "xpu", None)
    return bool(xpu is not None and xpu.is_available())
