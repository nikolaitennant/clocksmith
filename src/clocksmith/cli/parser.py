"""Command names, arguments and dispatch for the clocksmith executable."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from .. import __version__
from ..config import preset_names
from . import runs as run_commands
from . import studies as study_commands
from .runs import DEFAULT_CONFIG


def _override(text: str) -> tuple[str, Any]:
    key, separator, value = text.partition("=")
    if not separator or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    try:
        return key, yaml.safe_load(value)
    except yaml.YAMLError as exc:
        raise argparse.ArgumentTypeError(f"invalid YAML value for {key!r}") from exc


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
    evaluate.set_defaults(run=run_commands.evaluate)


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
    check.set_defaults(run=run_commands.check)

    correct = commands.add_parser(
        "batch-correct", parents=[data, common], help="write an scVI batch-corrected copy"
    )
    correct.set_defaults(run=run_commands.batch_correct)

    eda = commands.add_parser(
        "eda", parents=[data, common], help="summarise a dataset and check it for confounders"
    )
    eda.set_defaults(run=run_commands.eda)

    runs = commands.add_parser(
        "runs", parents=[data, common], help="list a dataset's runs, best ones marked"
    )
    runs.set_defaults(run=run_commands.runs)


def _add_export(commands: Any, common: argparse.ArgumentParser) -> None:
    export = commands.add_parser(
        "export", parents=[common], help="pack a trained run into a clock archive to share"
    )
    export.add_argument("run_name", nargs="?", metavar="RUN", help="run name or path")
    export.add_argument("-o", "--output", type=Path, required=True, help="the .zip to write")
    export.add_argument("--name", required=True, help="the clock's name, for its model card")
    export.add_argument("--description", default="", help="one paragraph for the model card")
    export.set_defaults(run=run_commands.export)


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
    acceleration.set_defaults(run=run_commands.acceleration)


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
        description="Build and test aging clocks from single-cell or single-nucleus RNA data.",
        epilog=(
            "Start with 'clocksmith demo' for a complete CPU example. "
            "For your own data, run 'clocksmith inspect cells.h5ad' to see the available "
            "matrices and sample columns. Use 'clocksmith COMMAND --help' for details."
        ),
    )
    parser.add_argument("--version", action="version", version=f"clocksmith {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    _add_studies(commands)
    _add_launcher(commands)

    preset = argparse.ArgumentParser(add_help=False)
    preset.add_argument(
        "--preset",
        choices=preset_names(),
        help="use a preset, such as the PyTorch implementation of TimeFlies",
    )

    init = commands.add_parser(
        "init", parents=[preset], help="write a commented config file to edit"
    )
    init.add_argument("path", nargs="?", type=Path, default=DEFAULT_CONFIG)
    init.set_defaults(run=run_commands.init)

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
    setup.set_defaults(run=run_commands.setup)

    train = commands.add_parser("train", parents=[data, common, preset], help="train a model")
    train.add_argument("--target", help=".obs column to predict (data.target)")
    train.add_argument("--model", help="model name (see clocksmith catalog)")
    train.add_argument("--name", help="name of the run folder")
    train.add_argument("--no-eval", action="store_true", help="skip the held-out evaluation")
    train.set_defaults(run=run_commands.train)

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
    predict.set_defaults(run=run_commands.predict)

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
    explain.set_defaults(run=run_commands.explain)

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
    compare.set_defaults(run=run_commands.compare)

    tune = commands.add_parser(
        "tune", parents=[common], help="search hyperparameters on the validation set"
    )
    tune.add_argument("spec", type=Path, help="YAML file with a 'space' section")
    tune.add_argument("--fresh", action="store_true", help="start over instead of continuing")
    tune.set_defaults(run=run_commands.tune)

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
    launch.set_defaults(run=study_commands.launch)


def _add_studies(commands: Any) -> None:
    demo = commands.add_parser(
        "demo",
        help="run a grouped study on simulated data and write an HTML report",
        description="Fit a ridge clock on CPU and hold out whole simulated animals.",
    )
    demo.add_argument(
        "--output",
        type=Path,
        default=Path("results/demo"),
        help="dedicated study folder (default: results/demo)",
    )
    demo.add_argument("-v", "--verbose", action="store_true", help="show every fit and warning")
    demo.set_defaults(run=study_commands.demo)
    inventory = commands.add_parser("catalog", help="list models and six research recipes")
    inventory.add_argument("--html", type=Path, metavar="RESULTS", help="index local studies")
    inventory.set_defaults(run=study_commands.catalog)
    inspect = commands.add_parser("inspect", help="inspect matrices and metadata before fitting")
    inspect.add_argument("data", type=Path)
    inspect.set_defaults(run=study_commands.inspect)
    study = commands.add_parser("study", help="preview, run or resume a grouped study")
    study.add_argument("plan", type=_existing_file)
    study.add_argument("--data", type=Path)
    study.add_argument("--output", type=Path)
    modes = study.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="show the queue without writing")
    modes.add_argument("--review", action="store_true", help="only write the cohort review")
    study.set_defaults(run=study_commands.study)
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
    transfer.set_defaults(run=study_commands.transfer)


def _existing_file(text: str) -> Path:
    path = Path(text)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"no such file: {text}")
    return path
