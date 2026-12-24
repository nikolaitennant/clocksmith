"""Commands for grouped studies, frozen clocks and local workspaces."""

from __future__ import annotations

import argparse
import json
import sys

import yaml

from ..errors import ConfigError


def demo(args: argparse.Namespace) -> None:
    """Run the quick start with a held-out prediction for each simulated animal."""
    import pandas as pd

    from ..datasets import synthetic
    from ..studies.study import prepare

    folder = args.output
    if folder.exists() and (
        not folder.is_dir() or (any(folder.iterdir()) and not (folder / "study.sha256").is_file())
    ):
        raise ConfigError(f"Choose an empty folder with --output. {folder} is already in use.")

    cells = synthetic()
    study = prepare(cells, age="age", sample="animal", units="months", layer="X")
    print(f"Simulated study with {cells.n_obs} cells from {cells.obs.animal.nunique()} animals.")
    print("Each animal is held out once. Fitting a ridge clock on CPU...", flush=True)
    result = study.bulk().benchmark(
        models=["ridge"],
        task="regression",
        folds=3,
        device="cpu",
        output=folder,
        details={"source": "Simulated counts for 18 animals at 3, 12 and 24 months."},
    )
    (folder / "reproduce.txt").write_text(
        "Run clocksmith demo in a new folder to regenerate the simulated data and study.\n",
        encoding="utf8",
    )
    controls = pd.read_csv(folder / "controls.csv").groupby("control")["unit_mae"].mean()
    print("\nMean absolute error per animal in months (lower is better)")
    print(f"  Ridge clock          {result.scores()['unit_mae']:.2f}")
    print(f"  Sequencing depth     {controls['depth']:.2f}")
    print(f"  Training median      {controls['median']:.2f}")
    print(f"  Training mean        {controls['training_mean']:.2f}")
    print("\nOlder animals in this simulation have higher total counts.")
    if controls["depth"] <= result.scores()["unit_mae"]:
        print(
            "Depth alone matched or beat the clock. Check this before interpreting gene rankings."
        )
    else:
        print("The clock had lower error than the depth control on these simulated animals.")
    print(f"\nOpen the report at {(folder / 'index.html').resolve()}")
    print("To explore your own data, run clocksmith inspect cells.h5ad")


def launch(args: argparse.Namespace) -> None:
    """Start JupyterLab or install a workspace shortcut."""
    from ..launcher import launch

    launch(args.workspace, browser=not args.no_browser, shortcut=args.install_shortcut)


def catalog(args: argparse.Namespace) -> None:
    """List the available models or index existing reports."""
    from ..studies.catalog import catalog, gallery

    if args.html:
        print(gallery(args.html))
        return

    print(yaml.safe_dump(catalog(), sort_keys=False))


def inspect(args: argparse.Namespace) -> None:
    """Show matrix and annotation choices without fitting."""
    from ..studies.inputs import inspect_data

    print(json.dumps(inspect_data(args.data), indent=2, default=str))


def study(args: argparse.Namespace) -> None:
    """Preview, review or run a grouped study."""
    from ..studies.catalog import read_plan, review_file
    from ..studies.engine import run_plan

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


def transfer(args: argparse.Namespace) -> None:
    """Check, apply or validate a clock in another cohort."""
    from ..studies.transfer import load_clock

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
