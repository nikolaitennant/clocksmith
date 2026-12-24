"""Commands for checking inputs and managing individual runs and searches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .. import files, pipeline, results
from ..config import Config, default_config_text, load_config, preset_text
from ..errors import ConfigError
from ..files import IMPORTANCE_FILE, SUMMARY_FILE

DEFAULT_CONFIG = Path("clocksmith.yaml")


def _config(args: argparse.Namespace) -> Config:
    path = args.config
    if path is None and DEFAULT_CONFIG.exists():
        path = DEFAULT_CONFIG
    preset = getattr(args, "preset", None)
    overrides = dict(args.overrides)
    if getattr(args, "data", None) is not None:
        overrides["data.file"] = str(args.data)
    for option, key in (("target", "data.target"), ("model", "model.name")):
        if getattr(args, option, None) is not None:
            overrides[key] = getattr(args, option)
    return load_config(path, overrides=overrides, preset=preset)


def _print_scores(title: str, scores: dict[str, Any], task: str) -> None:
    values = "  ".join(
        f"{name} {scores[name]:.4f}"
        for name in files.headline_scores(task)
        if scores.get(name) is not None
    )
    print(f"{title:<12}{values}")
    if split := scores.get("split"):
        print(f"Test unit   {split['test_unit']}   {scores['n_cells']:,} cells, equal cell weights")
        if not split["groups"]:
            print("Group overlap unknown. Check donor or sample IDs before inferring independence.")
        for column, counts in split["groups"].items():
            print(
                f"  {column}   {counts['shared']}/{counts['tested']} test groups "
                "shared with training or validation"
            )


def init(args: argparse.Namespace) -> None:
    """Create a configuration file from the defaults or a preset."""
    if args.path.exists():
        raise ConfigError(f"{args.path} already exists; not overwriting it")
    text = preset_text(args.preset) if args.preset else default_config_text()
    args.path.write_text(text, encoding="utf-8")
    if args.path == DEFAULT_CONFIG:
        print(f"Wrote {args.path}. Commands run from this directory will use it.")
    else:
        print(f"Wrote {args.path}. Use it with: clocksmith <command> -c {args.path}")


def setup(args: argparse.Namespace) -> None:
    """Choose the held-out observations for a dataset."""
    from ..data.holdout import create_holdout

    path = create_holdout(_config(args), force=args.force)
    record = json.loads(path.read_text(encoding="utf-8"))
    held_out, total = len(record["held_out"]), record["n_cells_in_dataset"]
    print(f"Held out {held_out:,} of {total:,} cells for evaluation, listed in {path}")


def check(args: argparse.Namespace) -> None:
    """Check input annotations, expression and sample balance."""
    from dataclasses import asdict

    from ..data.checks import check

    report = check(
        _config(args),
        sample=args.sample,
        batch=args.batch,
        group_by=args.group_by,
        expect_zero=args.expect_zero,
        profiles=not args.quick,
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    print(f"Checked {report.n_cells:,} cells and {report.n_genes:,} genes.")
    if report.n_samples is None:
        print("Sample checks skipped. Give --sample to check replication and depth.")
    else:
        print(f"Samples: {report.n_samples:,}")
        if report.depth_r is not None:
            print(f"Median depth vs target: r = {report.depth_r:+.3f}")
        else:
            print("Sample-level depth correlation could not be estimated.")
    print(f"Warnings: {len(report.warnings)}")
    if args.strict:
        report.raise_for_warnings()


def train(args: argparse.Namespace) -> None:
    """Fit one clock and report its run folder."""
    config = _config(args)
    result = pipeline.train(config, name=args.name, evaluate_after=not args.no_eval)
    task = config.model.task
    _print_scores("validation", result.validation, task)
    if result.evaluation is not None:
        _print_scores("held-out", result.evaluation, task)
    print(f"Run saved to {result.run_dir}")


def evaluate(args: argparse.Namespace) -> None:
    """Score a saved run on held-out or external observations."""
    config = _config(args)
    run_dir = pipeline.find_run(config, args.run_name)
    cells = {
        key: value
        for key, value in (("sex", args.sex), ("cell_type", args.cell_type))
        if value is not None
    }
    scores = pipeline.evaluate(
        run_dir, device=config.device, data=args.external, layer=args.layer, **cells
    )
    stored = pipeline.load_run_config(run_dir)
    _print_scores("external" if args.external else "held-out", scores, stored.model.task)
    print(f"Results written to {pipeline.evaluation_dir(run_dir, data=args.external, **cells)}")


def _run_dir(config: Config, run_name: str | None) -> Path:
    """Find a trained run in this project, or a shared clock by name, archive or URL."""
    from ..clocks import CLOCKS, fetch_clock

    if run_name is not None and (
        run_name in CLOCKS or run_name.endswith(".zip") or "://" in run_name
    ):
        return fetch_clock(run_name)
    return pipeline.find_run(config, run_name)


def export(args: argparse.Namespace) -> None:
    """Package a local run for another project."""
    from ..clocks import export_clock

    run_dir = pipeline.find_run(_config(args), args.run_name)
    digest = export_clock(run_dir, args.output, name=args.name, description=args.description)
    print(f"Wrote {args.output}\nsha256 {digest}")


def predict(args: argparse.Namespace) -> None:
    """Write one prediction for each input observation."""
    import anndata as ad

    config = _config(args)
    run_dir = _run_dir(config, args.run_name)
    table = pipeline.predict(
        run_dir, ad.read_h5ad(args.file), device=config.device, layer=args.layer
    )
    table.to_csv(args.output)
    print(f"Wrote predictions for {len(table):,} cells to {args.output}")


def acceleration(args: argparse.Namespace) -> None:
    """Compare age estimates across groups."""
    import anndata as ad

    from ..accelerate import acceleration, calibrate

    config = _config(args)
    run_dir = _run_dir(config, args.run_name)
    predictions = pipeline.predict(
        run_dir,
        ad.read_h5ad(args.file),
        device=config.device,
        missing_genes=args.missing_genes,
        layer=args.layer,
    )
    calibration = None
    if args.calibrate:
        is_reference = predictions[args.by].astype(str) == args.reference
        calibration = calibrate(predictions, is_reference, age=args.age, sample=args.sample)
        print(
            f"Calibrated on {calibration.n_points} samples at ages "
            f"{', '.join(f'{age:g}' for age in calibration.ages)}: "
            f"{calibration.slope:.2f} clock days per real day (r {calibration.r:.3f}). "
            "Differences below are in days."
        )
    table = acceleration(
        predictions,
        args.by,
        args.reference,
        within=args.within,
        sample=args.sample,
        calibration=calibration,
    )
    table.to_csv(args.output, index=False)
    print(table.round(3).to_string(index=False))
    print(f"Written to {args.output}")


def explain(args: argparse.Namespace) -> None:
    """Rank genes for a saved model."""
    from .. import interpret

    run_dir = pipeline.find_run(_config(args), args.run_name)
    importance = interpret.explain(run_dir)
    print(importance.head(10).round(4).to_string())
    print(f"Full table written to {run_dir / IMPORTANCE_FILE}")


def compare(args: argparse.Namespace) -> None:
    """Run or preview a comparison queue."""
    from .. import search

    if args.config:
        raise ConfigError("compare takes its config from the spec file's 'base' key, not -c")
    table = search.compare(args.spec, dict(args.overrides), fresh=args.fresh, dry_run=args.dry_run)
    print(table.round(4).to_string())


def tune(args: argparse.Namespace) -> None:
    """Search model settings using the validation set."""
    from .. import search

    if args.config:
        raise ConfigError("tune takes its config from the spec file's 'base' key, not -c")
    best, trials = search.tune(args.spec, dict(args.overrides), fresh=args.fresh)
    print(trials.sort_values(trials.columns[-1]).round(5).to_string())
    from ..data import io

    best_file = io.dataset_dir(best) / f"{args.spec.stem}-best.yaml"
    print(f"Best settings written to {best_file}\nTrain with: clocksmith train -c {best_file}")


def batch_correct(args: argparse.Namespace) -> None:
    """Prepare a batch-corrected expression layer."""
    from ..batch_correction import batch_correct

    path = batch_correct(_config(args))
    print(f"Wrote the corrected copy to {path}")
    print("Train on it by adding: -s data.batch_corrected=true")


def eda(args: argparse.Namespace) -> None:
    """Write exploratory plots for a dataset."""
    from .. import eda

    out_dir = eda.run(_config(args))
    print(f"Report written to {out_dir / 'report.html'}")


def runs(args: argparse.Namespace) -> None:
    """List runs in a dataset directory."""
    config = _config(args)
    dataset_dir = results.lookup_dir(config)
    table = results.runs(config if config.data.file is not None else dataset_dir)
    if table.empty:
        print(f"No runs in {dataset_dir} yet")
        return
    shown = [c for c in ("held_out_accuracy", "held_out_mae") if c in table]
    context = [
        "input_status",
        "test_unit",
        "weighting",
        "group_column",
        "test_groups",
        "shared_groups",
    ]
    view = table[["run", *shown, *context]].assign(
        best=table["best"].map({True: "best", False: ""})
    )
    print(view.to_string(index=False, na_rep="?", float_format=lambda value: f"{value:.4f}"))
    print(f"All columns in {dataset_dir / SUMMARY_FILE}")
