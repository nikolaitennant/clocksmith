"""Use the existing sample rotations to try Clocksmith's grouped study API.

Place tms_brain.h5ad and peterpan.h5ad in the supplied folder. The optional
fly check takes a seeded subset from each library to exercise the GPU path.
For the full reference benchmark use timeflies_libraries.py.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import anndata as ad
from clock_collection import partition
from timeflies_libraries import PATTERN, folds

import clocksmith as cs
from clocksmith.data.holdout import cell_groups

LOG = logging.getLogger("clocksmith.examples")


def mammals(folder: Path, output: Path) -> None:
    """Train on one summed RNA profile per individual using the collection folds."""
    for name, sample, task, units, species in [
        ("tms_brain", "mouse", "regression", "months", "mouse"),
        ("peterpan", "animal", "classification", "age class", "naked mole-rat"),
    ]:
        study = cs.prepare(
            folder / (name + ".h5ad"), age="age", sample=sample, layer="X", units=units
        )
        groups = partition(study.cells.obs, sample)
        result = study.bulk().benchmark(
            models=["ridge", "elastic_net"],
            task=task,
            folds=groups,
            device="cpu",
            details={"species": species, "tissue": "brain" if name == "tms_brain" else "skin"},
            permutations=1000 if task == "regression" else 0,
            output=output / name,
        )
        LOG.info("%s %s", name, result.scores())


def fly(atlas: Path, output: Path, device: str) -> None:
    """Exercise both library rotations with exactly 64 nuclei per included library."""
    data = ad.read_h5ad(atlas, backed="r")
    try:
        obs = data.obs.copy()
        obs["library"] = cell_groups(obs, "library", PATTERN)
        for name, df in [("all", obs), ("afca", obs[obs.dataset == "AFCA"])]:
            groups = folds(df)
            included = df[df.sex.isin(["male", "female"])]
            subset = included.groupby("library", observed=True).sample(n=64, random_state=42)
            cells = data[obs.index.isin(subset.index)].to_memory()
            cells.obs["library"] = obs.loc[cells.obs_names, "library"]
            study = cs.prepare(
                cells,
                age="age",
                sample="library",
                batch="dataset",
                sex="sex",
                cell_type="afca_annotation_broad",
                units="days",
                layer="X",
                highly_variable=512,
            )
            result = study.benchmark(
                models=["ridge", "mlp", "cnn"],
                complexity="small",
                settings={"training.batch_size": 128, "training.epochs": 3, "training.patience": 2},
                folds=groups,
                seeds=[42],
                device=device,
                output=output / name,
                details={
                    "species": "Drosophila melanogaster",
                    "tissue": "head",
                    "cohort": "Engineering trial with 64 nuclei per library",
                },
            )
            record = {
                "source": str(atlas.resolve()),
                "eligible": len(included),
                "sampled": len(cells),
                "libraries": included.library.nunique(),
                "folds": groups,
                "scores": result.scores(),
            }
            (output / name / "subset.json").write_text(
                json.dumps(record, indent=2), encoding="utf8"
            )
            LOG.info("%s %s", name, result.scores())
    finally:
        data.file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--atlas", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/paired-pilots"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    mammals(args.folder, args.output)
    if args.atlas:
        fly(args.atlas, args.output, args.device)
