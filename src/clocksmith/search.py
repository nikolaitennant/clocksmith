"""Running many configurations: side-by-side comparisons and hyperparameter search.

Both are described by a small YAML file. A comparison lists named variants of
a base config::

    data: cells.h5ad              # optional; or data.file in the base config
    base: my_config.yaml          # optional; defaults to the packaged config
    preset: timeflies             # optional; a packaged preset on top of the base
    runs:
      cnn: {}
      mlp: {model.name: mlp}
      males_only: {data.sex: male}

A search gives a space to sample from::

    data: cells.h5ad
    method: tpe                   # tpe | random | grid
    n_trials: 30
    space:
      training.learning_rate: {low: 1.0e-4, high: 1.0e-2, log: true}
      cnn.dropout: {low: 0.1, high: 0.6}
      training.batch_size: [16, 32, 64]

Searches are scored on validation cells only. The held-out evaluation set is
never used to choose between configurations.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from . import files, pipeline, results
from .config import Config, load_config
from .data import io
from .data.holdout import create_holdout
from .errors import ClocksmithError, ConfigError
from .files import METRICS_FILE, RUN_FILE

logger = logging.getLogger(__name__)


def _read_spec(path: Path, required: str) -> tuple[Config, dict[str, Any]]:
    try:
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ConfigError(f"Cannot read {path}: {error.strerror}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"{path} is not valid YAML: {error}") from error
    if not isinstance(spec, dict) or not isinstance(spec.get(required), dict) or not spec[required]:
        raise ConfigError(f"{path}: expected a non-empty '{required}' section")
    base = spec.get("base")
    overrides = {}
    if spec.get("data") is not None:
        # Relative to the spec file, like `base`, so the pair can move together.
        overrides["data.file"] = str(path.parent / spec["data"])
    config = load_config(
        path.parent / base if base else None, overrides=overrides, preset=spec.get("preset")
    )
    return config, spec


def _study_name(config: Config, stem: str) -> str:
    """Prefix for one invocation's runs, distinct from any earlier invocation's."""
    project_dir = io.dataset_dir(config)
    base = f"{stem}-{datetime.now(UTC):%Y%m%d-%H%M%S}"
    candidates = itertools.chain([base], (f"{base}-{n}" for n in itertools.count(2)))
    return next(name for name in candidates if not any(project_dir.glob(f"{name}-*")))


def _row(name: str, config: Config, run_dir: Path) -> dict[str, Any]:
    """One line of a comparison table, read back from a finished run."""
    record = json.loads((run_dir / RUN_FILE).read_text("utf-8"))
    held_out = json.loads((run_dir / METRICS_FILE).read_text("utf-8"))
    return {
        "run": name,
        "model": config.model.name,
        "folder": run_dir.name,
        **{f"validation_{k}": v for k, v in _headline(record["validation"]).items()},
        **{f"held_out_{k}": v for k, v in _headline(held_out).items()},
        **results.test_columns(held_out),
        "summary": _summary(held_out),
    }


def _summary(scores: Mapping[str, Any]) -> str:
    return "  ".join(f"{k} {v:.4f}" for k, v in _headline(scores).items() if v is not None)


def _headline(scores: Mapping[str, Any]) -> dict[str, Any]:
    task = "classification" if "accuracy" in scores else "regression"
    return {name: scores.get(name) for name in files.headline_scores(task)}


def _variants(base: Config, runs: Mapping[str, Any]) -> dict[str, Config]:
    """Resolve the entire queue before launching the first expensive model."""
    variants = {}
    for name, changes in runs.items():
        if not isinstance(name, str) or not name.strip() or any(c in name for c in "/\\"):
            raise ConfigError(f"Invalid queue entry name: {name!r}")
        if changes is not None and not isinstance(changes, Mapping):
            raise ConfigError(f"Run {name!r} needs a mapping of setting names to values")
        try:
            variants[name] = base.with_overrides(changes or {})
        except ConfigError as error:
            raise ConfigError(f"Run {name!r} failed: {error}") from error
    return variants


def _run_variant(config: Config, name: str, run_name: str) -> dict[str, Any]:
    """Keep incompatible OpenMP runtimes and GPU allocations in separate processes."""
    with tempfile.TemporaryDirectory() as scratch:
        config_file = Path(scratch) / files.CONFIG_FILE
        config_file.write_text(yaml.safe_dump(config.to_dict()), encoding="utf-8")
        done = subprocess.run(
            [sys.executable, "-m", "clocksmith", "train", "-c", config_file, "--name", run_name],
            capture_output=True,
            text=True,
            check=False,
        )
    if done.returncode != 0:
        message = done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "no output"
        raise ClocksmithError(f"Run '{name}' failed: {message}")
    for line in done.stderr.splitlines():
        if "WARNING" in line:
            logger.warning("%s: %s", name, line)
    return _row(name, config, io.dataset_dir(config) / run_name)


def _checkpoint(base: Config, path: Path, rows: list[dict[str, Any]]) -> pd.DataFrame:
    table = pd.DataFrame(rows).drop(columns="summary").set_index("run")
    folder = io.dataset_dir(base)
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f"{path.stem}.csv"
    if destination.name == files.SUMMARY_FILE:
        destination = folder / "summary-comparison.csv"
    temp = destination.with_suffix(".csv.tmp")
    table.to_csv(temp)
    temp.replace(destination)
    return table


def compare(
    spec_path: Path,
    overrides: Mapping[str, Any] | None = None,
    *,
    fresh: bool = False,
    dry_run: bool = False,
) -> pd.DataFrame:
    """Train every variant in a comparison file and tabulate the results.

    Each variant is trained in its own Python process, which keeps memory
    from accumulating across runs and lets PyTorch and XGBoost models be
    compared on macOS, where they cannot share a process.

    Parameters
    ----------
    spec_path
        The comparison file; see the module docstring for its format.
    overrides
        Dotted-key settings applied to every variant.
    dry_run
        Return the validated queue with pending and reusable runs. No files are written.
    fresh
        Train every variant, even those whose identical run already finished.
        By default those are reused, so an interrupted comparison picks up
        where it stopped.

    Returns
    -------
    pandas.DataFrame
        One row per variant with its validation and held-out scores, also
        written to ``<spec name>.csv`` in the dataset's results folder.
    """
    base, spec = _read_spec(spec_path, "runs")
    base = base.with_overrides(overrides or {})
    study = _study_name(base, spec_path.stem)
    variants = _variants(base, spec["runs"])
    rows = []
    for number, (name, config) in enumerate(variants.items(), start=1):
        finished = None if fresh else results.find_finished(config, evaluated=True)
        if dry_run:
            rows.append(
                {
                    "run": name,
                    "model": config.model.name,
                    "seed": config.seed,
                    "status": "reuse" if finished else "pending",
                    "dataset": io.dataset_name(config),
                }
            )
            continue
        if finished is not None:
            logger.info("[%d/%d] %s: already done (%s)", number, len(variants), name, finished.name)
            row = _row(name, config, finished)
        else:
            logger.info("[%d/%d] Training %s", number, len(variants), name)
            row = _run_variant(config, name, f"{study}-{name}")
            logger.info("[%d/%d] %s: %s", number, len(variants), name, row["summary"])
        rows.append(row)
        table = _checkpoint(base, spec_path, rows)
    return pd.DataFrame(rows).set_index("run") if dry_run else table


def _suggest(trial: Any, name: str, choice: Any) -> Any:
    if isinstance(choice, list):
        # Options may be lists themselves (layer sizes), which Optuna cannot
        # hash, so the trial records which option was picked by position.
        return choice[trial.suggest_categorical(name, list(range(len(choice))))]
    if isinstance(choice, dict) and {"low", "high"} <= set(choice):
        low, high, log = choice["low"], choice["high"], bool(choice.get("log", False))
        if isinstance(low, int) and isinstance(high, int):
            return trial.suggest_int(name, low, high, log=log)
        return trial.suggest_float(name, low, high, log=log)
    raise ConfigError(f"space.{name}: expected a list of options or {{low, high[, log]}}")


def _sampler(
    optuna: Any, method: str, space: Mapping[str, Any], spec: Mapping[str, Any], seed: int
) -> tuple[Any, int]:
    """Return the Optuna sampler for ``method`` and how many trials it should run."""
    if method == "grid":
        if not all(isinstance(choice, list) for choice in space.values()):
            raise ConfigError("method 'grid' needs every entry of 'space' to be a list of options")
        grid = {name: list(range(len(choice))) for name, choice in space.items()}
        return optuna.samplers.GridSampler(grid, seed=seed), math.prod(map(len, grid.values()))
    if method in ("tpe", "random"):
        samplers = {"tpe": optuna.samplers.TPESampler, "random": optuna.samplers.RandomSampler}
        return samplers[method](seed=seed), int(spec.get("n_trials", 20))
    raise ConfigError(f"method: {method!r} is not one of 'tpe', 'random', 'grid'")


def _search_identity(base: Config, space: dict[str, Any], method: str) -> dict[str, Any]:
    """Identify the experiment independently of its trial budget."""
    if not results.split_digest(io.dataset_dir(base)):
        create_holdout(base)
    return {
        "base": results.fingerprint(base),
        "inputs": results.input_signature(base),
        "method": method,
        "space": space,
        "order": list(space),
    }


def _resume_search(study: Any, identity: dict[str, Any], metric: str) -> None:
    if not study.trials:
        study.set_user_attr("metric", metric)
        study.set_user_attr("identity", identity)
        return

    # An integer can be a feature count where the equal float is a fraction.
    attrs = study.user_attrs
    saved = json.dumps(attrs.get("identity"), sort_keys=True)
    if attrs.get("metric") != metric or saved != json.dumps(identity, sort_keys=True):
        raise ConfigError(
            "The search settings, data or split changed, or the existing study cannot be "
            "verified. Choose a new search name or use --fresh to replace the old search."
        )


@contextmanager
def _open_search(
    optuna: Any, base: Config, spec_path: Path, spec: Mapping[str, Any], metric: str, fresh: bool
) -> Iterator[tuple[Any, int]]:
    """Bind an Optuna study to its inputs and release SQLite on every exit path."""
    from sqlalchemy.pool import NullPool

    space = spec["space"]
    method = spec.get("method", "tpe")
    sampler, n_trials = _sampler(optuna, method, space, spec, base.seed)
    if n_trials <= 0:
        raise ConfigError("Search requires at least one trial and a nonempty space")
    fixed = {
        "model.task",
        "data.target",
        "data.file",
        "data.name",
        "data.batch_corrected",
        "output.root",
        "genes.sex_genes",
        "genes.autosomal_genes",
    }
    sections = {key.split(".")[0] for key in fixed}
    if any(name in sections or name in fixed or name.split(".")[0] == "holdout" for name in space):
        raise ConfigError(
            "Use dotted settings and keep the task, target, input and holdout fixed across trials."
        )
    out_dir = io.dataset_dir(base)
    storage_file = out_dir / f"{spec_path.stem}.optuna.db"
    if storage_file.exists() and not fresh and not results.split_digest(out_dir):
        raise ConfigError("The original split is missing. Restore split.json or use --fresh.")
    identity = _search_identity(base, space, method)

    out_dir.mkdir(parents=True, exist_ok=True)
    if fresh:
        storage_file.unlink(missing_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # No connection pool, so every connection is closed as soon as it is used.
    storage = optuna.storages.RDBStorage(
        f"sqlite:///{storage_file.as_posix()}", engine_kwargs={"poolclass": NullPool}
    )
    try:
        study = optuna.create_study(
            study_name=spec_path.stem,
            storage=storage,
            load_if_exists=True,
            direction="maximize" if metric == "accuracy" else "minimize",
            sampler=sampler,
        )
        _resume_search(study, identity, metric)
        if "prefix" not in study.user_attrs:
            study.set_user_attr("prefix", _study_name(base, spec_path.stem))
        yield study, n_trials
    finally:
        storage.engine.dispose()


def tune(
    spec_path: Path, overrides: Mapping[str, Any] | None = None, *, fresh: bool = False
) -> tuple[Config, pd.DataFrame]:
    """Search a hyperparameter space, scoring each trial on validation cells.

    Classification maximises validation accuracy; regression minimises
    validation mean absolute error.

    Parameters
    ----------
    spec_path
        The search file; see the module docstring for its format.
    overrides
        Dotted-key settings applied to every trial.
    fresh
        Start a new search. By default a search of the same file continues
        where the last one stopped: its trials are kept in
        ``<spec name>.optuna.db`` in the dataset's results folder, and only the
        trials still missing from ``n_trials`` are run.

    Returns
    -------
    best : Config
        The base config with the best trial's settings applied. It is also
        written to ``<spec name>-best.yaml`` in the dataset's results folder, ready to
        pass to ``clocksmith train``.
    trials : pandas.DataFrame
        Every trial's settings and score, also written as a CSV next to it.
    """
    try:
        import optuna
    except ImportError as error:
        raise ClocksmithError(
            "Hyperparameter search needs optuna: pip install 'clocksmith[tune]'"
        ) from error

    base, spec = _read_spec(spec_path, "space")
    base = base.with_overrides(overrides or {})
    space: dict[str, Any] = spec["space"]
    method = spec.get("method", "tpe")
    classification = base.model.task == "classification"
    metric = "accuracy" if classification else "mae"

    with _open_search(optuna, base, spec_path, spec, metric, fresh) as (study, n_trials):
        prefix = study.user_attrs["prefix"]
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if done:
            logger.info(
                "Continuing %s: %d of %d trials already done", spec_path.stem, len(done), n_trials
            )

        def objective(trial: Any) -> float:
            settings = {name: _suggest(trial, name, choice) for name, choice in space.items()}
            result = pipeline.train(
                base.with_overrides(settings),
                name=f"{prefix}-trial-{trial.number:03d}",
                evaluate_after=False,
            )
            score = float(result.validation[metric])
            # Kept with the trial, so a search continued later still knows them.
            trial.set_user_attr("settings", settings)
            values = [t.value for t in study.trials if t.value is not None] + [score]
            best = max(values) if classification else min(values)
            logger.info(
                "Trial %d/%d: validation %s %.4f (best so far %.4f)",
                trial.number + 1,
                n_trials,
                metric,
                score,
                best,
            )
            return score

        remaining = n_trials - len(done)
        if method == "grid":
            study.optimize(objective, n_trials=max(remaining, 0))
        else:
            # Storage remembers trials, not the sampler's random state. Use the same
            # per-trial stream whether the budget is run at once or extended later.
            start = len(study.trials)
            for number in range(start, start + remaining):
                seed = (base.seed + number) % (2**32)
                study.sampler, _ = _sampler(optuna, method, space, spec, seed)
                study.optimize(objective, n_trials=1)
        finished = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        best_number = study.best_trial.number

    out_dir = io.dataset_dir(base)
    tried = {t.number: t.user_attrs["settings"] for t in finished}
    trials = pd.DataFrame(
        [
            {"trial": t.number, **t.user_attrs["settings"], f"validation_{metric}": t.value}
            for t in finished
        ]
    ).set_index("trial")
    # Taken from the settings as sampled: a round trip through the table
    # would turn integers into floats wherever a column also holds a null.
    best = base.with_overrides(tried[best_number])
    trials.to_csv(out_dir / f"{spec_path.stem}-trials.csv")
    (out_dir / f"{spec_path.stem}-best.yaml").write_text(
        yaml.safe_dump(best.to_dict(), sort_keys=False), encoding="utf-8"
    )
    return best, trials
