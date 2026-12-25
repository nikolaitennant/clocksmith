"""Type aliases shared across the package."""

from __future__ import annotations

import numpy as np
from scipy import sparse

Matrix = np.ndarray | sparse.csr_matrix
