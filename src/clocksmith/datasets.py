"""Small, reproducible example inputs for the public Python API."""

import anndata as ad
import numpy as np
import pandas as pd


def synthetic(*, seed: int = 9) -> ad.AnnData:
    """Generate raw counts for 18 simulated animals at 3, 12 and 24 months.

    Set seed to generate another cohort with the same design and local IDs.
    Each animal has a separate baseline for 48 genes and contributes 24 cells.
    The first eight genes have an added age effect. These counts illustrate
    grouped validation and provide no evidence about a biological clock.
    """
    rng = np.random.default_rng(seed)
    ages = np.repeat([3, 12, 24], 6)
    rates = rng.uniform(0.8, 2, (len(ages), 48))
    rates[:, :8] += ages[:, None] / 6
    counts = rng.poisson(np.repeat(rates, 24, axis=0)).astype(np.float32)
    obs = pd.DataFrame(
        {
            "age": np.repeat(ages, 24),
            "animal": np.repeat([f"animal-{i:02d}" for i in range(len(ages))], 24),
        },
        index=[f"cell-{i}" for i in range(len(counts))],
    )
    var = pd.DataFrame(index=[f"gene-{i}" for i in range(counts.shape[1])])
    return ad.AnnData(counts, obs=obs, var=var)
