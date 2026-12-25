"""Report external predictions and protect existing validation files."""

from __future__ import annotations

import filecmp
import json
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from ..._version import __version__
from ...errors import DataError
from . import common

if TYPE_CHECKING:
    from ..transfer import TransferResult


def write_transfer(result: TransferResult, folder: Path) -> Path:
    """Render in isolation. Only extend a report for the same predictions."""
    folder.mkdir(parents=True, exist_ok=True)
    reserved = ("study.sha256", "clock.json", "run.json", "comparison.json")
    if any((folder / name).exists() for name in reserved):
        raise DataError("This folder contains a fitted clock. Choose a new transfer folder.")
    names = [name.casefold() for name in result.tables]
    if (
        any(not name.isidentifier() for name in names)
        or "predictions" in names
        or len(set(names)) != len(names)
    ):
        raise DataError("Choose unique table names without spaces or path separators.")
    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        _render_transfer(result, stage)
        files = {f.name for f in stage.iterdir()}
        identity = {
            "source": result.provenance,
            "target": result.target,
            "sample": result.sample,
            "units": result.units,
        }
        marker = folder / "transfer.json"
        collisions = {name for name in files if (folder / name).exists()}
        previous: set[str] = set()
        error = "Different results already exist here. Choose a new transfer folder."
        if marker.exists():
            try:
                saved = json.loads(marker.read_text("utf8"))
                previous = set(saved.pop("files"))
            except (ValueError, AttributeError, KeyError, TypeError) as exc:
                raise DataError(error) from exc
            if saved != identity or not previous <= files or "predictions.csv" not in previous:
                raise DataError(error)
        if collisions != previous or any(
            not filecmp.cmp(folder / name, stage / name, shallow=False)
            for name in previous
            if name.endswith(".csv") or name == "compatibility.json"
        ):
            raise DataError(error)
        for name in sorted(files):
            (stage / name).replace(folder / name)
        marker.write_text(json.dumps({**identity, "files": sorted(files)}, indent=2), "utf8")
    return folder / "index.html"


def _query_methods(check: dict[str, Any]) -> list[str]:
    notes = []
    if "layer" in check:
        notes.append(f"The query expression source was {check['layer']}.")
    pooling = check.get("aggregation")
    if pooling:
        if pooling["preaggregated"]:
            notes.append(
                f"The query supplied {check['rows']} pooled profiles for {check['samples']} "
                "samples. The original sample count and exclusions are unknown."
            )
        else:
            notes.append(
                f"The {pooling['min_cells']}-cell minimum retained "
                f"{check['samples']} of {pooling['input_samples']} samples and "
                f"{check['rows']} of {pooling['input_profiles']} pooled profiles. "
                "Each score uses the retained profiles only."
            )
    return notes


def _transfer_bias(result: TransferResult) -> str:
    """Include labeled imports even when they have no validation tables."""
    if "samples" in result.tables:
        return common.age_bias(result.tables["samples"], result.units)
    if result.target not in result.predictions or result.sample is None:
        return ""
    try:
        _, samples = result._scored_samples()
    except DataError as exc:
        return common.warnings([f"Sample errors unavailable. {exc}"])
    return common.age_bias(samples, result.units)


def _render_transfer(result: TransferResult, folder: Path) -> Path:
    """Save native scores, coverage, censoring and independent-unit estimates."""
    result.predictions.to_csv(folder / "predictions.csv", index_label="observation")
    (folder / "compatibility.json").write_text(
        json.dumps(result.compatibility, indent=2), encoding="utf8"
    )
    (folder / "versions.json").write_text(json.dumps(common.versions(), indent=2), encoding="utf8")
    body = (
        f"<p>{escape(result.provenance)} · {len(result.predictions):,} profiles · "
        f"{escape(result.units)}</p>"
    )
    body += common.warnings(result.compatibility.get("warnings", []))
    body += _transfer_bias(result)
    if "coverage" in result.compatibility:
        body += f"<p>Model gene coverage {result.compatibility['coverage']:.1%}</p>"
    methods = [
        "# Transfer methods",
        f"Clocksmith {__version__} used {len(result.predictions):,} profiles. "
        f"Source {result.provenance}.",
        f"The response was {result.target} in {result.units}. Sample identifier "
        f"was {result.sample}.",
        "Native contrasts average within independent samples before comparison. A "
        "difference in clock readings does not establish a change in aging rate.",
    ]
    for note in _query_methods(result.compatibility):
        methods.append(note)
        body += "<p>" + escape(note) + "</p>"
    for name, table in result.tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
        body += "<h2>" + escape(name.replace("_", " ").title()) + "</h2>"
        if name == "calibration_summary":
            body += (
                "<p>Coverage includes every eligible control. Group MAE gives each "
                "represented group equal weight. Matched group MAE uses only the same "
                "controls supported by all three methods. Missing groups contribute "
                "to coverage only. The linear fit can extrapolate.</p>"
            )
            methods.append(
                "Native sample means, a linear fit of age on those means and a bounded "
                "inverse curve were compared with one control group held out at a time. "
                "Matched errors average within group first, then across represented groups."
            )
        if name == "calibration_groups":
            absent = table.loc[table.retained.eq(0)]
            if not absent.empty:
                body += common.warnings(
                    [
                        f"{method} had no supported controls in "
                        f"{', '.join(rows.held_group.astype(str))}."
                        for method, rows in absent.groupby("method")
                    ]
                )
        if name == "prediction_intervals":
            first = table.iloc[0]
            note = (
                f"Split conformal intervals target {first['coverage']:.1%} marginal coverage. "
                f"The radius uses {int(first['n_calibration'])} independent calibration samples. "
                "These intervals assume exchangeable samples and a fixed clock. Coverage can "
                "change across studies or subgroups."
            )
            methods.append(note)
            body += "<p>" + escape(note) + "</p>"
        if name == "control_order" and table.order.ne("increasing").any():
            body += common.warnings(
                [
                    "Age ordering failed or could not be checked in some controls. "
                    "Do not interpret their shifts as changes in age."
                ]
            )
        body += common.table(table)
        if name == "samples":
            body += common.sample_plot(table, folder, result.units)
        if name == "calibration":
            good = table.status.eq("supported")
            message = (
                f"{int(good.sum())} of {len(good)} controls could be calibrated out "
                "of sample. Contrasts stay on the native clock scale."
            )
            body += "<p>" + message + "</p>"
            methods.append("Control curves excluded each held group in turn. " + message)
        if name == "composition":
            methods.append(
                "Standardization used the mean reference sample fractions on types "
                "present in every subject in the stratum. Coverage is the retained "
                "reference fraction."
            )
        if name == "matched":
            methods.append(
                "Differences use independent sample means and Welch intervals. Unmatched "
                "strata and unreplicated comparisons are marked."
            )
    body += (
        "<p>Contrasts are descriptive. Review matching, calibration support and "
        "tissue composition before interpreting shifts.</p>"
    )
    (folder / "methods.md").write_text("\n\n".join(methods) + "\n", encoding="utf8")
    return common.page(
        folder / "index.html",
        "Clock transfer",
        body,
        sorted(f.name for f in folder.iterdir() if f.is_file() and f.name != "index.html"),
    )
