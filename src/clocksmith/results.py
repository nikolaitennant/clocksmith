"""Where runs go, what they are called, and finding them again.

Every run of a dataset gets its own folder in the dataset's results folder,
named after what it predicted, on which cells, with which model and when::

    results/drosophila_head_aging/
        split.json
        summary.csv
        age-all-cells-cnn-20261218-191230/
        age-males-logistic-20261218-193005/

``summary.csv`` lists every run with its scores and is rewritten after each
one. Any command that takes a run also accepts ``latest`` (the newest run) and
``best`` (the run with the best validation score among runs that predicted
the same thing from the same cells).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anndata as ad
import pandas as pd
import yaml

from .config import Config
from .data import io
from .data.quality import profile_ids
from .errors import DataError
from .files import (
    CLASSIFICATION_SCORES,
    CONFIG_FILE,
    METRICS_FILE,
    PREPROCESSOR_FILE,
    REGRESSION_SCORES,
    RUN_FILE,
    SPLIT_FILE,
    SUMMARY_FILE,
)
from .files import headline_scores as _headline
from .models.files import SHAPE_FILE, SKLEARN_FILE, WEIGHTS_FILE, XGBOOST_FILE

logger = logging.getLogger(__name__)

# The names callers have always used for these, kept so their imports still work.
CLASSIFICATION = CLASSIFICATION_SCORES
REGRESSION = REGRESSION_SCORES

_GENE_LABELS = {
    "remove_sex": "no-sex-genes",
    "remove_autosomal": "no-autosomal-genes",
    "remove_unaccounted": "listed-genes",
    "only_lnc": "lnc-only",
    "remove_lnc": "no-lnc",
    "balance_autosomal_to_sex": "autosomal-balanced",
    "balance_non_lnc_to_lnc": "lnc-balanced",
    "shuffle": "shuffled-genes",
}


def _slug(text: object) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", str(text).lower()).strip("-")


def cells_label(config: Config) -> str:
    """Describe the cells and genes a run uses, e.g. ``"males-afca"``.

    This label is for display. Distinct filters can yield the same filename.
    """
    data, genes = config.data, config.genes
    parts = []
    if data.sex != "all":
        parts.append(f"{data.sex}s")
    elif not data.include_mixed_sex:
        parts.append("no-mixed-sex")
    if data.cell_type != "all":
        parts.append(_slug(data.cell_type))
    for column, values in data.where.items():
        parts.append(_slug(f"{column}-{'-'.join(values)}"))
    if data.split.method == "column":
        parts.append(_slug(f"{data.split.column}-{'-'.join(data.split.train)}"))
    if data.batch_corrected:
        parts.append("batch-corrected")
    parts += [label for flag, label in _GENE_LABELS.items() if getattr(genes, flag)]
    if genes.version:
        panel = (genes.version, genes.annotation, genes.types, genes.include)
        parts.append("panel-" + hashlib.sha256(json.dumps(panel).encode()).hexdigest()[:10])
    if genes.highly_variable:
        parts.append(f"hvg{genes.highly_variable}")
    if data.max_genes:
        parts.append(f"{data.max_genes}-genes")
    if data.max_cells:
        parts.append(f"{data.max_cells}-cells")
    if config.normalize:
        parts.append("normalized")
    return "-".join(parts) or "all-cells"


def cohort_key(config: Config) -> str:
    """Distinguish cell selections whose human-readable names happen to match."""
    data = config.to_dict()["data"]
    for key in ("file", "name", "target"):
        data.pop(key, None)
    if config.data.cell_type == "all":
        data.pop("cell_type_column", None)
    data["where"] = {k: sorted(v) for k, v in config.data.where.items()}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def _selection(record: dict[str, Any], run_file: Path) -> str:
    if "cohort_key" in record:
        return str(record["cohort_key"])
    saved = run_file.with_name(CONFIG_FILE)
    if saved.exists():
        return cohort_key(Config.from_dict(yaml.safe_load(saved.read_text("utf8"))))
    return "unknown"


def target_label(config: Config) -> str:
    """Return the target, marked when it is predicted as a number rather than a class."""
    suffix = "-regression" if config.model.task == "regression" else ""
    return _slug(config.data.target) + suffix


def new_run_dir(config: Config, name: str | None = None) -> Path:
    """Choose a run's folder, without creating it yet.

    The folder is made only once there is something to put in it, so a run
    that fails on its inputs leaves nothing behind.
    """
    dataset_dir = io.dataset_dir(config)
    if name is not None:
        if name in ("best", "latest"):
            raise DataError(f"'{name}' is reserved; choose another run name")
        if (dataset_dir / name).exists():
            raise DataError(f"{dataset_dir / name} already exists; choose another run name")
        return dataset_dir / name
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    base = f"{target_label(config)}-{cells_label(config)}-{config.model.name}-{stamp}"
    candidates = itertools.chain([base], (f"{base}-{n}" for n in itertools.count(2)))
    return next(dataset_dir / c for c in candidates if not (dataset_dir / c).exists())


def fingerprint(config: Config) -> str:
    """Identify a run's settings, ignoring where results go and which device ran it."""
    values = config.to_dict()
    values.pop("device", None)
    values.pop("output", None)
    if config.evaluation.library_pattern is None:
        values["evaluation"].pop("library_pattern", None)
    # Preserve the identity of fits saved before versioned gene panels were available.
    if config.genes.version is None:
        for key in ("annotation", "types", "include", "version"):
            values["genes"].pop(key, None)
    if config.genes.shuffle_seed is None:
        values["genes"].pop("shuffle_seed", None)
    for section, key in (("data", "file"), ("genes", "sex_genes"), ("genes", "autosomal_genes")):
        if values[section].get(key):
            values[section][key] = str(Path(values[section][key]).resolve())
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:16]


def input_signature(config: Config, adata: ad.AnnData | None = None) -> str:
    """Bind a resumable job to the actual split, counts, annotations and gene lists."""
    digest = hashlib.sha256()
    folder = io.dataset_dir(config)
    paths = [folder / SPLIT_FILE, config.genes.sex_genes, config.genes.autosomal_genes]
    if config.data.batch_corrected:
        paths.append(folder / io.BATCH_CORRECTED_FILE)
    elif adata is None:
        paths.append(config.data.file)
    else:
        cells = io.load(config, adata)
        for frame in (cells.obs, cells.var):
            digest.update(str(frame.columns.tolist()).encode())
            digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
        for key in profile_ids(cells):
            digest.update(key or bytes(16))
    for source in paths:
        if source is None:
            continue
        path = Path(source)
        if not path.is_file():
            raise DataError(f"Cannot verify input {path} for this run")
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def split_digest(folder: Path) -> str | None:
    """Identify the shared split without reading the expression file for every summary."""
    path = folder / SPLIT_FILE
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def verify_input(run_dir: Path, signature: str) -> bool:
    """Check the source and original split before rescoring or explaining a run."""
    record = run_dir / RUN_FILE
    expected = (
        json.loads(record.read_text("utf8")).get("input_signature") if record.is_file() else None
    )
    if not expected:
        logger.warning(
            "No original input signature for %s. Verify the source and split.", run_dir.name
        )
        return False
    if expected != signature:
        raise DataError(
            "The data or split changed. Restore the original inputs and split.json for this run."
        )
    return True


def find_finished(
    config: Config, *, evaluated: bool, adata: ad.AnnData | None = None
) -> Path | None:
    """Return a finished run with exactly these settings, if the dataset has one."""
    dataset_dir = io.dataset_dir(config)
    wanted = fingerprint(config)
    signature = None
    for run_file in sorted(dataset_dir.glob(f"*/{RUN_FILE}")):
        record = json.loads(run_file.read_text("utf-8"))
        complete = not evaluated or (run_file.parent / METRICS_FILE).exists()
        if record.get("fingerprint") != wanted or not complete:
            continue
        if (
            not (dataset_dir / SPLIT_FILE).is_file()
            or not (run_file.parent / PREPROCESSOR_FILE).is_file()
        ):
            continue
        artifacts = (
            (WEIGHTS_FILE, SHAPE_FILE)
            if config.model.is_neural
            else (XGBOOST_FILE,)
            if config.model.name == "xgboost"
            else (SKLEARN_FILE,)
        )
        if any(not (run_file.parent / name).is_file() for name in (*artifacts, CONFIG_FILE)):
            continue
        if signature is None:
            signature = input_signature(config, adata)
        if record.get("input_signature") == signature:
            return run_file.parent
    return None


def _recorded_cells(record: dict[str, Any], run_file: Path) -> str:
    """Keep runs made with the old mixed-sex default in the right comparison group."""
    label: str = record["cells"]
    config_file = run_file.with_name(CONFIG_FILE)
    if "include_mixed_sex" in record or not config_file.is_file():
        return label
    saved = yaml.safe_load(config_file.read_text("utf-8"))
    return cells_label(Config.from_dict(saved))


def test_columns(scores: dict[str, Any]) -> dict[str, Any]:
    """Keep one primary grouping in CSVs. The full breakdown stays in metrics.json."""
    split = scores.get("split", {})
    groups = split.get("groups", {})
    column = split.get("group_column")
    counts = groups.get(column, {})
    return {
        "test_unit": split.get("test_unit", "unknown"),
        "validation_unit": split.get("validation_unit", "unknown"),
        "weighting": split.get("weighting", "unknown"),
        "test_cells": scores.get("n_cells"),
        "group_column": column,
        "test_groups": counts.get("tested"),
        "shared_groups": counts.get("shared"),
    }


def runs(source: Config | str | Path) -> pd.DataFrame:
    """Every run of a dataset, oldest first, with its scores.

    Parameters
    ----------
    source
        A config naming the dataset, the dataset's ``.h5ad`` file (its runs
        are looked for under the default results folder), or the dataset's
        results folder.

    Returns
    -------
    pandas.DataFrame
        One row per run: its name, when it was made, the ``target``, the
        ``cells`` it used and its ``model``, validation and held-out scores,
        and ``best``, true for the best run of each target and set of cells.
    """
    if isinstance(source, str | Path) and Path(source).suffix == ".h5ad":
        source = Config().with_overrides({"data.file": str(source)})
    if isinstance(source, Config):
        return _run_table(io.dataset_dir(source), source)
    return _run_table(Path(source))


def _run_table(
    dataset_dir: Path, config: Config | None = None, *, signature: str | None = None
) -> pd.DataFrame:
    """Folder listings use split history. A supplied dataset also verifies its contents."""
    rows = []
    current = split_digest(dataset_dir)
    if config and current and (config.data.file is not None or config.data.batch_corrected):
        signature = input_signature(config)
    for run_file in sorted(Path(dataset_dir).glob(f"*/{RUN_FILE}")):
        record = json.loads(run_file.read_text("utf-8"))
        original = record.get("split_sha256")
        status = "unknown" if not original else "current" if original == current else "changed"
        input_status = "unknown"
        if signature is not None and record.get("input_signature"):
            input_status = "current" if signature == record["input_signature"] else "different"
        metrics_file = run_file.with_name(METRICS_FILE)
        held_out = json.loads(metrics_file.read_text("utf-8")) if metrics_file.exists() else {}
        names = _headline(record["task"])
        rows.append(
            {
                "run": run_file.parent.name,
                "created": record["created"],
                "_written": run_file.stat().st_mtime_ns,
                "target": record["target"],
                "task": record["task"],
                "cells": _recorded_cells(record, run_file),
                "model": record["model"],
                "split_status": status,
                "input_status": input_status,
                "cohort_key": _selection(record, run_file),
                **{f"validation_{n}": record["validation"].get(n) for n in names},
                **{f"held_out_{n}": held_out.get(n) for n in names},
                **test_columns(held_out),
            }
        )
    columns = ["run", "created", "target", "task", "cells", "model"]
    table = pd.DataFrame(rows, columns=columns if not rows else None)
    if table.empty:
        return table.assign(best=pd.Series(dtype=bool))
    table = (
        table.sort_values(["created", "_written"], kind="stable")
        .drop(columns="_written")
        .reset_index(drop=True)
    )
    table["best"] = False
    for _, group in table.groupby(["target", "task", "cells", "cohort_key"], sort=False):
        # Preserve historical comparisons in folders containing only older records.
        current_runs = group.loc[group["split_status"] == "current"]
        eligible = group if group["split_status"].eq("unknown").all() else current_runs
        if signature is not None:
            eligible = eligible.loc[eligible["input_status"] == "current"]
        if not eligible.empty:
            table.loc[_best_index(eligible), "best"] = True
    return table


def _best_index(group: pd.DataFrame) -> Any:
    """Row label of the best run: highest validation accuracy, or lowest MAE."""
    if group["task"].iloc[0] == "classification":
        return group["validation_accuracy"].astype(float).idxmax()
    return group["validation_mae"].astype(float).idxmin()


def write_summary(dataset_dir: Path, *, signature: str | None = None) -> pd.DataFrame:
    """Rewrite ``summary.csv`` from the runs in the folder, and return the table."""
    table = _run_table(dataset_dir, signature=signature)
    table.to_csv(dataset_dir / SUMMARY_FILE, index=False)
    return table


def lookup_dir(config: Config) -> Path:
    """Return the dataset folder to look for runs in.

    When the config names no dataset and the results folder holds exactly one,
    that one is meant.
    """
    try:
        return io.dataset_dir(config)
    except DataError:
        candidates = [path.parent for path in config.output.root.glob(f"*/{SUMMARY_FILE}")]
        if len(candidates) == 1:
            return candidates[0]
        raise


def find_run(config: Config, run: str | Path | None = None) -> Path:
    """Resolve a run folder.

    Parameters
    ----------
    config
        Names the dataset and, for ``best``, the target and cells to choose among.
    run
        A path to a run folder; a run name in the dataset's results folder;
        ``"latest"`` or ``None`` for the newest run; or ``"best"``.
    """
    if run is not None and run not in ("best", "latest"):
        path = Path(run)
        if (path / RUN_FILE).exists():
            return path
    dataset_dir = lookup_dir(config)
    if run is not None and run not in ("best", "latest"):
        if (dataset_dir / str(run) / RUN_FILE).exists():
            return dataset_dir / str(run)
        raise DataError(f"No run found at {run} or {dataset_dir / str(run)}")

    table = _run_table(dataset_dir, config if run == "best" else None)
    if table.empty:
        raise DataError(f"No runs in {dataset_dir} yet. Run `clocksmith train` first.")
    if run == "best":
        mine = table[
            (table["target"] == config.data.target)
            & (table["task"] == config.model.task)
            & (table["cells"] == cells_label(config))
            & (table["cohort_key"] == cohort_key(config))
        ]
        if mine.empty:
            kinds = sorted(
                {f"{t} on {c}" for t, c in zip(table["target"], table["cells"], strict=True)}
            )
            raise DataError(
                f"No runs predict {config.data.target} on {cells_label(config)} in "
                f"{dataset_dir}. Runs there predict: {', '.join(kinds)}"
            )
        if not mine["best"].any():
            if mine["split_status"].eq("current").any():
                raise DataError(
                    "No run matches the current inputs. Restore the original data or choose "
                    "a historical run by name."
                )
            raise DataError("The saved split changed. Restore split.json or choose a run by name.")
        return dataset_dir / str(mine.loc[mine["best"], "run"].iloc[0])
    return dataset_dir / str(table["run"].iloc[-1])
