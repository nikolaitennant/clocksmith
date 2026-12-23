"""The ``clocksmith`` command."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from . import __version__, files, pipeline, results
from .config import Config, default_config_text, load_config, preset_names, preset_text
from .errors import ClocksmithError, ConfigError
from .files import IMPORTANCE_FILE, SUMMARY_FILE

DEFAULT_CONFIG = Path("clocksmith.yaml")


def _override(text: str) -> tuple[str, Any]:
    key, separator, value = text.partition("=")
    if not separator or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    return key, yaml.safe_load(value)


def _add_evaluate(commands: Any, common: argparse.ArgumentParser) -> None:
    evaluate = commands.add_parser(
        "evaluate", parents=[common], help="score a trained run on the held-out set"
    )
    evaluate.add_argument(
        "run_name", nargs="?", metavar="RUN", help="run name or path, latest or best"
    )
    evaluate.add_argument("--sex", help="score held-out cells of this sex instead")
    evaluate.add_argument("--cell-type", help="score held-out cells of this cell type instead")
    evaluate.add_argument(
        "--data",
        dest="external",
        metavar="FILE",
        type=_existing_file,
        help="score every cell of another .h5ad file instead",
    )
    evaluate.add_argument("--layer", help="Expression layer of the external file")
    evaluate.set_defaults(run=_evaluate)


def _add_dataset_commands(
    commands: Any, data: argparse.ArgumentParser, common: argparse.ArgumentParser
) -> None:
    check = commands.add_parser(
        "check", parents=[data, common], help="check counts and study design without training"
    )
    check.add_argument("--target", help="target column (default: age)")
    check.add_argument("--sample", help="sample, library or animal identifier column")
    check.add_argument("--batch", help="batch column (default: dataset if present)")
    check.add_argument(
        "--group-by", nargs="+", default=[], help="count samples per target and these columns"
    )
    check.add_argument(
        "--expect-zero",
        nargs=3,
        action="append",
        metavar=("COLUMN", "VALUE", "GENE"),
        default=[],
        help="flag positive expression in these cells (repeatable)",
    )
    check.add_argument("--strict", action="store_true", help="fail if any warnings are found")
    check.add_argument("--quick", action="store_true", help="skip expression duplicate scan")
    check.add_argument("--json", type=Path, help="save the report as JSON")
    check.set_defaults(run=_check)

    correct = commands.add_parser(
        "batch-correct", parents=[data, common], help="write an scVI batch-corrected copy"
    )
    correct.set_defaults(run=_batch_correct)

    eda = commands.add_parser(
        "eda", parents=[data, common], help="summarise a dataset and check it for confounders"
    )
    eda.set_defaults(run=_eda)

    runs = commands.add_parser(
        "runs", parents=[data, common], help="list a dataset's runs, best ones marked"
    )
    runs.set_defaults(run=_runs)


def _add_export(commands: Any, common: argparse.ArgumentParser) -> None:
    export = commands.add_parser(
        "export", parents=[common], help="pack a trained run into a clock archive to share"
    )
    export.add_argument("run_name", nargs="?", metavar="RUN", help="run name or path")
    export.add_argument("-o", "--output", type=Path, required=True, help="the .zip to write")
    export.add_argument("--name", required=True, help="the clock's name, for its model card")
    export.add_argument("--description", default="", help="one paragraph for the model card")
    export.set_defaults(run=_export)


def _add_acceleration(commands: Any, common: argparse.ArgumentParser) -> None:
    acceleration = commands.add_parser(
        "acceleration",
        parents=[common],
        help="apply a trained run to a new file and compare predicted age between groups",
    )
    acceleration.add_argument(
        "file", type=_existing_file, help=".h5ad file with the cells to score"
    )
    acceleration.add_argument("--by", required=True, help=".obs column naming each cell's group")
    acceleration.add_argument("--reference", required=True, help="the group to compare against")
    acceleration.add_argument(
        "--within",
        nargs="+",
        default=[],
        metavar="COLUMN",
        help="columns to match on, e.g. age sex",
    )
    acceleration.add_argument("--layer", help="X, raw or a named expression layer")
    acceleration.add_argument("--sample", help=".obs column naming each cell's animal or library")
    acceleration.add_argument("--run", dest="run_name", metavar="RUN", help="run name or path")
    acceleration.add_argument(
        "--calibrate",
        action="store_true",
        help="rescale readings to real days using the reference group's own ages",
    )
    acceleration.add_argument(
        "--age",
        default="age",
        help="column holding true age, for --calibrate (default: age)",
    )
    acceleration.add_argument(
        "--missing-genes",
        choices=["error", "zero"],
        default="error",
        help="'zero' scores a file that lacks some of the model's genes",
    )
    acceleration.add_argument("-o", "--output", type=Path, default=Path("acceleration.csv"))
    acceleration.set_defaults(run=_acceleration)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for every subcommand."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "-c",
        "--config",
        type=Path,
        metavar="FILE",
        help="YAML config file (default: ./clocksmith.yaml if present)",
    )
    common.add_argument(
        "-s",
        "--set",
        dest="overrides",
        type=_override,
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one setting, e.g. -s model.name=mlp (repeatable)",
    )
    noise = common.add_mutually_exclusive_group()
    noise.add_argument("-v", "--verbose", action="store_true", help="also log fine detail")
    noise.add_argument("-q", "--quiet", action="store_true", help="show results and warnings only")

    parser = argparse.ArgumentParser(
        prog="clocksmith",
        description="Train and evaluate aging clocks on single-nucleus RNA-seq data.",
    )
    parser.add_argument("--version", action="version", version=f"clocksmith {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    preset = argparse.ArgumentParser(add_help=False)
    preset.add_argument(
        "--preset",
        choices=preset_names(),
        help="start from a packaged set of settings; 'timeflies' is the published fly-head model",
    )

    init = commands.add_parser(
        "init", parents=[preset], help="write a commented config file to edit"
    )
    init.add_argument("path", nargs="?", type=Path, default=DEFAULT_CONFIG)
    init.set_defaults(run=_init)

    data = argparse.ArgumentParser(add_help=False)
    data.add_argument(
        "data", nargs="?", type=_existing_file, metavar="DATA", help=".h5ad file (or data.file)"
    )

    setup = commands.add_parser(
        "setup",
        parents=[data, common, preset],
        help="choose the held-out cells now (training otherwise does it the first time)",
    )
    setup.add_argument("--force", action="store_true", help="choose again, replacing the split")
    setup.set_defaults(run=_setup)

    train = commands.add_parser("train", parents=[data, common, preset], help="train a model")
    train.add_argument("--target", help=".obs column to predict (data.target)")
    train.add_argument("--model", help="model name (see clocksmith catalog)")
    train.add_argument("--name", help="name of the run folder")
    train.add_argument("--no-eval", action="store_true", help="skip the held-out evaluation")
    train.set_defaults(run=_train)

    _add_evaluate(commands, common)

    predict = commands.add_parser(
        "predict", parents=[common], help="apply a trained run to any .h5ad file"
    )
    predict.add_argument("file", type=_existing_file, help=".h5ad file with the cells to score")
    predict.add_argument(
        "--run",
        dest="run_name",
        metavar="RUN",
        help="run name or path, or a clock archive or URL (default: latest)",
    )
    predict.add_argument("-o", "--output", type=Path, default=Path("predictions.csv"))
    predict.add_argument("--layer", help="X, raw or a named expression layer")
    predict.set_defaults(run=_predict)

    _add_acceleration(commands, common)
    _add_export(commands, common)

    explain = commands.add_parser(
        "explain",
        parents=[common],
        help="attribute a run's predictions to genes with SHAP",
    )
    explain.add_argument(
        "run_name", nargs="?", metavar="RUN", help="run name or path, latest or best"
    )
    explain.set_defaults(run=_explain)

    compare = commands.add_parser(
        "compare",
        aliases=["queue"],
        parents=[common],
        help="train several variants and tabulate their scores",
    )
    compare.add_argument("spec", type=Path, help="YAML file with a 'runs' section")
    compare.add_argument(
        "--fresh", action="store_true", help="train every variant, even ones already done"
    )
    compare.add_argument("--dry-run", action="store_true", help="preview pending and reusable runs")
    compare.set_defaults(run=_compare)

    tune = commands.add_parser(
        "tune", parents=[common], help="search hyperparameters on the validation set"
    )
    tune.add_argument("spec", type=Path, help="YAML file with a 'space' section")
    tune.add_argument("--fresh", action="store_true", help="start over instead of continuing")
    tune.set_defaults(run=_tune)

    _add_launcher(commands)
    _add_studies(commands)
    _add_dataset_commands(commands, data, common)
    return parser


def _add_launcher(commands: Any) -> None:
    launch = commands.add_parser("launch", help="open the quickstart notebook in JupyterLab")
    launch.add_argument("--workspace", type=Path, help="project directory (default: ~/Clocksmith)")
    mode = launch.add_mutually_exclusive_group()
    mode.add_argument("--no-browser", action="store_true", help="start without opening a tab")
    mode.add_argument(
        "--install-shortcut", action="store_true", help="create a local app shortcut and exit"
    )
    launch.set_defaults(run=_launch)


def _launch(args: argparse.Namespace) -> None:
    from .launcher import launch

    launch(args.workspace, browser=not args.no_browser, shortcut=args.install_shortcut)


def _add_studies(commands: Any) -> None:
    inventory = commands.add_parser("catalog", help="list models and six research recipes")
    inventory.add_argument("--html", type=Path, metavar="RESULTS", help="index local studies")
    inventory.set_defaults(run=_catalog)
    inspect = commands.add_parser("inspect", help="inspect matrices and metadata before fitting")
    inspect.add_argument("data", type=Path)
    inspect.set_defaults(run=_inspect)
    study = commands.add_parser("study", help="preview, run or resume a grouped study")
    study.add_argument("plan", type=_existing_file)
    study.add_argument("--data", type=Path)
    study.add_argument("--output", type=Path)
    modes = study.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="show the queue without writing")
    modes.add_argument("--review", action="store_true", help="only write the cohort review")
    study.set_defaults(run=_study)
    transfer = commands.add_parser("transfer", help="audit or score a query with a local clock")
    transfer.add_argument("clock")
    transfer.add_argument("--sha256", help="trusted archive or pretrained manifest checksum")
    transfer.add_argument("data", type=Path)
    transfer.add_argument("--sample", help="donor or animal ID column in the new study")
    transfer.add_argument("--layer", help="X, raw or a named expression layer")
    transfer.add_argument(
        "--aggregated", action="store_true", help="input already has one row per pooled group"
    )
    transfer.add_argument(
        "--output", type=Path, default=Path("results/transfer"), help="dedicated report folder"
    )
    transfer.add_argument("--missing-genes", choices=("error", "zero"), default="error")
    actions = transfer.add_mutually_exclusive_group()
    actions.add_argument("--check", action="store_true", help="check inputs without predicting")
    actions.add_argument("--validate", action="store_true", help="score against known ages")
    transfer.set_defaults(run=_transfer)


def _catalog(args: argparse.Namespace) -> None:
    from .studies.catalog import catalog, gallery

    if args.html:
        print(gallery(args.html))
        return

    print(yaml.safe_dump(catalog(), sort_keys=False))


def _inspect(args: argparse.Namespace) -> None:
    from .studies.inputs import inspect_data

    print(json.dumps(inspect_data(args.data), indent=2, default=str))


def _study(args: argparse.Namespace) -> None:
    from .studies.catalog import read_plan, review_file
    from .studies.engine import run_plan

    if args.review:
        print(review_file(args.plan, data=args.data, output=args.output))
        return
    queue = read_plan(args.plan, data=args.data, output=args.output)
    print(json.dumps(queue.preview(), indent=2))
    if args.dry_run:
        return
    result = run_plan(queue)
    print(result.leaderboard().to_string())
    print(queue.output / "index.html")


def _transfer(args: argparse.Namespace) -> None:
    from .studies.transfer import load_clock

    clock = load_clock(args.clock, sha256=args.sha256)
    query = {"sample": args.sample, "layer": args.layer, "aggregated": args.aggregated}
    if args.check:
        check = clock.check_compatibility(args.data, **query)
        print(json.dumps(check, indent=2))
        return
    apply = clock.validate if args.validate else clock.apply
    result = apply(args.data, missing_genes=args.missing_genes, **query)
    report = result.publication_report(args.output)
    if args.validate:
        check = result.compatibility
        total = check.get("aggregation", {}).get("input_samples")
        count = f"{check['samples']} of {total}" if total else str(check["samples"])
        print(f"Validated on {count} samples ({check['rows']} profiles)")
        print(result.tables["performance"].to_string(index=False))
    for warning in result.compatibility["warnings"]:
        print(f"warning: {warning}", file=sys.stderr)
    print(report)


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


def _init(args: argparse.Namespace) -> None:
    if args.path.exists():
        raise ConfigError(f"{args.path} already exists; not overwriting it")
    text = preset_text(args.preset) if args.preset else default_config_text()
    args.path.write_text(text, encoding="utf-8")
    if args.path == DEFAULT_CONFIG:
        print(f"Wrote {args.path}. Commands run from this directory will use it.")
    else:
        print(f"Wrote {args.path}. Use it with: clocksmith <command> -c {args.path}")


def _setup(args: argparse.Namespace) -> None:
    from .data.holdout import create_holdout

    path = create_holdout(_config(args), force=args.force)
    record = json.loads(path.read_text(encoding="utf-8"))
    held_out, total = len(record["held_out"]), record["n_cells_in_dataset"]
    print(f"Held out {held_out:,} of {total:,} cells for evaluation, listed in {path}")


def _check(args: argparse.Namespace) -> None:
    from dataclasses import asdict

    from .data.checks import check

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


def _train(args: argparse.Namespace) -> None:
    config = _config(args)
    result = pipeline.train(config, name=args.name, evaluate_after=not args.no_eval)
    task = config.model.task
    _print_scores("validation", result.validation, task)
    if result.evaluation is not None:
        _print_scores("held-out", result.evaluation, task)
    print(f"Run saved to {result.run_dir}")


def _evaluate(args: argparse.Namespace) -> None:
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
    from .clocks import CLOCKS, fetch_clock

    if run_name is not None and (
        run_name in CLOCKS or run_name.endswith(".zip") or "://" in run_name
    ):
        return fetch_clock(run_name)
    return pipeline.find_run(config, run_name)


def _export(args: argparse.Namespace) -> None:
    from .clocks import export_clock

    run_dir = pipeline.find_run(_config(args), args.run_name)
    digest = export_clock(run_dir, args.output, name=args.name, description=args.description)
    print(f"Wrote {args.output}\nsha256 {digest}")


def _predict(args: argparse.Namespace) -> None:
    import anndata as ad

    config = _config(args)
    run_dir = _run_dir(config, args.run_name)
    table = pipeline.predict(
        run_dir, ad.read_h5ad(args.file), device=config.device, layer=args.layer
    )
    table.to_csv(args.output)
    print(f"Wrote predictions for {len(table):,} cells to {args.output}")


def _acceleration(args: argparse.Namespace) -> None:
    import anndata as ad

    from .accelerate import acceleration, calibrate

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


def _explain(args: argparse.Namespace) -> None:
    from . import interpret

    run_dir = pipeline.find_run(_config(args), args.run_name)
    importance = interpret.explain(run_dir)
    print(importance.head(10).round(4).to_string())
    print(f"Full table written to {run_dir / IMPORTANCE_FILE}")


def _compare(args: argparse.Namespace) -> None:
    from . import search

    if args.config:
        raise ConfigError("compare takes its config from the spec file's 'base' key, not -c")
    table = search.compare(args.spec, dict(args.overrides), fresh=args.fresh, dry_run=args.dry_run)
    print(table.round(4).to_string())


def _tune(args: argparse.Namespace) -> None:
    from . import search

    if args.config:
        raise ConfigError("tune takes its config from the spec file's 'base' key, not -c")
    best, trials = search.tune(args.spec, dict(args.overrides), fresh=args.fresh)
    print(trials.sort_values(trials.columns[-1]).round(5).to_string())
    from .data import io

    best_file = io.dataset_dir(best) / f"{args.spec.stem}-best.yaml"
    print(f"Best settings written to {best_file}\nTrain with: clocksmith train -c {best_file}")


def _batch_correct(args: argparse.Namespace) -> None:
    from .batch_correction import batch_correct

    path = batch_correct(_config(args))
    print(f"Wrote the corrected copy to {path}")
    print("Train on it by adding: -s data.batch_corrected=true")


def _eda(args: argparse.Namespace) -> None:
    from . import eda

    out_dir = eda.run(_config(args))
    print(f"Report written to {out_dir / 'report.html'}")


def _runs(args: argparse.Namespace) -> None:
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


class _Formatter(logging.Formatter):
    """Plain messages, with warnings and errors marked as such."""

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        if record.levelno >= logging.WARNING:
            return f"{record.levelname.lower()}: {message}"
        return message


def _setup_logging(args: argparse.Namespace) -> None:
    """Send clocksmith's progress messages to standard error."""
    logger = logging.getLogger("clocksmith")
    for handler in [h for h in logger.handlers if getattr(h, "_clocksmith", False)]:
        logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_Formatter("%(message)s"))
    handler._clocksmith = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
    if getattr(args, "quiet", False):
        logger.setLevel(logging.WARNING)
    elif getattr(args, "verbose", False):
        logger.setLevel(logging.DEBUG)
    else:
        logger.setLevel(logging.INFO)


def _existing_file(text: str) -> Path:
    path = Path(text)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"no such file: {text}")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return its exit status."""
    args = build_parser().parse_args(argv)
    _setup_logging(args)
    try:
        args.run(args)
    except ClocksmithError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except OSError as error:
        # Files that cannot be read or written: a user's problem, not a bug.
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
