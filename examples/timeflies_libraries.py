"""Evaluate TimeFlies on libraries unseen during both fitting and early stopping.

Usage: python examples/timeflies_libraries.py atlas.h5ad --output runs --device cuda
Six preassigned folds. The single mixed-sex library has no comparable replicate
and is excluded from both conditions. Each retained library is tested once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

import clocksmith
from clocksmith import results
from clocksmith.data.holdout import cell_groups
from clocksmith.files import PREDICTIONS_FILE, RUN_FILE

PATTERN = r"^[ACGTN]+-[0-9a-f]+_+(.+)$"


def folds(obs: pd.DataFrame) -> list[list[str]]:
    """Balance each age and sex stratum, using a fixed random library order."""
    labels = obs[["age", "sex"]].astype(str).copy()
    labels["library"] = cell_groups(obs, "library", PATTERN)
    table = labels.drop_duplicates()
    if not table.library.is_unique:
        raise ValueError("Expected a single age and sex for each library")
    table = table[table.sex.isin(["female", "male"])]
    strata = table.groupby(["age", "sex"], sort=True)
    if not (strata.size() == 6).all() or len(strata) not in (6, 8):
        raise ValueError("Expected six libraries per age and sex in the TimeFlies atlas")
    # Key the permutation to the stratum, keeping the same AFCA folds in both analyses.
    order = [
        np.random.default_rng([42, int(age), int(sex == "male")]).permutation(sorted(block.library))
        for (age, sex), block in strata
    ]
    return [list(map(str, group)) for group in zip(*order, strict=True)]


def benchmark(atlas: Path, output: Path, device: str = "auto") -> pd.DataFrame:
    """Train both conditions from raw counts and verify every scored cell."""
    output.mkdir(parents=True, exist_ok=True)
    with atlas.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    stamp = output / "atlas.sha256"
    if stamp.exists() and stamp.read_text().strip() != digest:
        raise ValueError("Atlas changed. Choose a new output directory.")
    stamp.write_text(digest)
    data = ad.read_h5ad(atlas, backed="r")
    obs = data.obs.copy()
    data.file.close()
    obs["library"] = cell_groups(obs, "library", PATTERN)
    conditions = {"all": obs, "afca": obs[obs.dataset == "AFCA"]}
    rows = []
    for condition, subset in conditions.items():
        groups = folds(subset)
        included = subset[subset.sex.isin(["female", "male"])]
        scored: set[str] = set()
        for i, test in enumerate(groups):
            val = groups[(i + 1) % len(groups)]
            train = sorted(set(included.library) - set(test + val))
            key = f"{condition}-{i + 1}"
            logging.info("Training %s", key)
            settings = {
                "data.include_mixed_sex": False,
                "data.where": {"dataset": ["AFCA"]} if condition == "afca" else {},
                "holdout.group_by": "library",
                "holdout.group_pattern": PATTERN,
                "holdout.test_groups": test,
                "holdout.validation_groups": val,
                "evaluation.plots": False,
                "evaluation.group_by": ["library", "sex"],
            }
            result = clocksmith.train(
                atlas.resolve(),
                output=output.resolve(),
                dataset=key,
                preset="timeflies",
                device=device,
                settings=settings,
                seed=42,
                skip_existing=True,
            )
            run = result.run_dir
            info = json.loads((run / RUN_FILE).read_text(encoding="utf8"))
            # A barcode or library called "01" must stay distinct from "1".
            raw = pd.read_csv(run / PREDICTIONS_FILE, dtype=str, keep_default_na=False)
            pred = raw.set_index(raw.columns[0])
            expected = included.index[included.library.isin(test)]
            if (
                not pred.index.equals(expected)
                or not pred.index.is_unique
                or scored.intersection(pred.index)
            ):
                raise ValueError(f"Unexpected scored cells in {key}")
            scored.update(pred.index)
            for keys, field in [(train, "n_train_cells"), (val, "n_validation_cells")]:
                if info[field] != int(included.library.isin(keys).sum()):
                    raise ValueError(f"Wrong {field} in {key}")
            metrics = result.evaluation
            assert metrics is not None
            correct = pred.predicted == pred.age
            if not np.isclose(correct.mean(), metrics["accuracy"]):
                raise ValueError(f"Prediction table disagrees with metrics for {key}")
            by_library = correct.groupby(pred.library).mean()
            record = {
                "condition": condition,
                "fold": i + 1,
                "run": run.name,
                "accuracy": metrics["accuracy"],
                "f1": metrics["f1"],
                **results.test_columns(metrics),
                "depth": metrics["baselines"]["sequencing_depth"]["accuracy"],
                "mean_library_accuracy": by_library.mean(),
            }
            (run / "fold.json").write_text(
                json.dumps(
                    {
                        "train": train,
                        "validation": val,
                        "test": test,
                        "by_library": by_library.to_dict(),
                        "atlas_sha256": digest,
                    },
                    indent=2,
                )
            )
            logging.info("%s", record)
            rows.append(record)
            pd.DataFrame(rows).to_csv(output / "folds.csv", index=False)
        if scored != set(included.index):
            raise ValueError(f"Some libraries were missed in {condition}")
    return pd.DataFrame(rows)


def split_demo() -> pd.DataFrame:
    """Compare the two tests with known signals. Only temporary CPU fits are made."""
    from scipy import sparse
    from timeflies_accuracy import benchmark as reference

    rng = np.random.default_rng(122321)
    library = np.repeat(np.arange(48), 40)
    age = library // 12
    background = rng.poisson(0.25, (len(library), 96)).astype(np.float32)
    markers = rng.permutation(96)
    labels = rng.permutation(48)
    order = rng.permutation(len(library))
    obs = pd.DataFrame(
        {
            "age": np.array([5, 30, 50, 70])[age],
            "sex": np.array(["female", "male"])[library // 6 % 2],
            "dataset": np.where(age == 0, "FCA", "AFCA"),
            "library": [f"lib-{i:02d}" for i in labels[library]],
        },
        index=[f"cell-{i}" for i in range(len(library))],
    )
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        for name, signal in (("Library only", library), ("Age across libraries", age)):
            # Move the same number of counts. Only the marker identity changes.
            counts = background.copy()
            counts[np.arange(len(counts)), markers[signal]] += 60
            cells = ad.AnnData(sparse.csr_matrix(counts[order]), obs=obs.iloc[order].copy())
            root = Path(temp) / name
            root.mkdir()
            atlas = root / "synthetic.h5ad"
            cells.write_h5ad(atlas)
            scores = reference(atlas, root / "reference", "paper", "cpu")
            table = benchmark(atlas, root / "grouped", "cpu")
            folds = table.loc[table.condition == "all"]
            rows.append(
                {
                    "Simulated marker": name,
                    "New nuclei": np.mean(scores),
                    "New libraries": np.average(folds.accuracy, weights=folds.test_cells),
                }
            )
    return pd.DataFrame(rows).set_index("Simulated marker")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    benchmark(args.atlas, args.output, args.device)
