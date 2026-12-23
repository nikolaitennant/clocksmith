"""Benchmark the TimeFlies preset across five seeds on a single held-out set.

From the repository root, run
``uv run python examples/timeflies_accuracy.py atlas.h5ad --output results``.
Add ``--recipe december`` for the earlier PyTorch benchmark. Use a separate
output root when changing input files or clocksmith versions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from statistics import mean, stdev

import clocksmith
from clocksmith import results
from clocksmith.data.io import dataset_dir
from clocksmith.files import RUN_FILE, SPLIT_FILE

SEEDS = (42, 11, 1, 100, 999)
logger = logging.getLogger("timeflies_accuracy")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _prepare(config: clocksmith.Config) -> None:
    """Check input and split identity before resuming a partially finished benchmark."""
    folder = dataset_dir(config)
    manifest = folder / "benchmark.json"
    if folder.exists() and not manifest.exists() and any(folder.iterdir()):
        raise clocksmith.DataError(f"Unrecognised results in {folder}. Choose a fresh --output.")
    assert config.data.file is not None
    atlas = _digest(config.data.file)
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if not (folder / SPLIT_FILE).is_file():
            raise clocksmith.DataError("Missing benchmark split. Choose a fresh --output.")
    else:
        saved = None
    split = clocksmith.create_holdout(config)
    identity = {
        "atlas_sha256": atlas,
        "split_sha256": _digest(split),
        "clocksmith": clocksmith.__version__,
        "settings": config.to_dict(),
        "seeds": list(SEEDS),
    }
    if saved is not None and saved != identity:
        raise clocksmith.DataError("Benchmark inputs or version changed. Choose a fresh --output.")
    manifest.write_text(json.dumps(identity, indent=2), encoding="utf-8")


def benchmark(atlas: Path, output: Path, recipe: str, device: str) -> list[float]:
    """Train or reuse the five models and record every score and split size."""
    if recipe not in {"paper", "december"}:
        raise ValueError("Choose the paper or december recipe")
    settings = {
        "data.file": atlas.resolve(),
        "data.name": f"timeflies-{recipe}",
        "output.root": output.resolve(),
        "device": device,
        "seed": SEEDS[0],
        "evaluation.plots": False,
    }
    if recipe == "december":
        settings.update({"training.validation_fraction": 0.1, "data.include_mixed_sex": False})
    config = clocksmith.load_config(preset="timeflies", overrides=settings)
    _prepare(config)
    scores: list[float] = []
    rows = []
    for seed in SEEDS:
        result = clocksmith.train(config, seed=seed, skip_existing=True)
        assert result.evaluation is not None
        run = json.loads((result.run_dir / RUN_FILE).read_text(encoding="utf-8"))
        accuracy = result.evaluation["accuracy"]
        scores.append(accuracy)
        rows.append(
            {
                "seed": seed,
                "run": result.run_dir.name,
                "train": run["n_train_cells"],
                "validation": run["n_validation_cells"],
                "test": result.evaluation["n_cells"],
                "accuracy": accuracy,
                **results.test_columns(result.evaluation),
            }
        )
        logger.info("Seed %d accuracy %.6f", seed, accuracy)
    summary = {"runs": rows, "mean": mean(scores), "sample_sd": stdev(scores)}
    destination = dataset_dir(config) / "accuracy.json"
    destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Mean %.6f, sample SD %.6f. Saved %s", mean(scores), stdev(scores), destination)
    return scores


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--recipe", choices=["paper", "december"], default="paper")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    benchmark(args.atlas, args.output, args.recipe, args.device)
