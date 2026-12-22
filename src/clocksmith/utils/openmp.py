"""Guard against a known crash between PyTorch and XGBoost on macOS."""

from __future__ import annotations

import sys

from ..errors import ClocksmithError


def refuse_openmp_clash(*, loading: str, loaded: str) -> None:
    """Raise if ``loaded`` is already imported and would clash with ``loading``.

    On macOS, PyTorch bundles its own OpenMP runtime while XGBoost links
    against Homebrew's. With both active in one process the interpreter
    segfaults or deadlocks, so clocksmith imports each of them only when a
    model needs it and stops here rather than let the process die.
    """
    if sys.platform == "darwin" and loaded in sys.modules:
        raise ClocksmithError(
            f"On macOS, {loading} and {loaded} cannot be used in the same Python "
            f"process ({loaded} is already loaded). Run this model in a separate "
            "process, for example with its own `clocksmith train` command."
        )
