"""Fit a batch correction and apply the saved transform."""

from .fit import LATENT_KEY, batch_correct, verify_correction

__all__ = ["LATENT_KEY", "batch_correct", "verify_correction"]
