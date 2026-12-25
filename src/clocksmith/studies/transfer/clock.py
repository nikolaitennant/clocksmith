"""Apply a frozen clock to an independent cohort."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ...clocks import fetch_clock
from ...data.prepare import MissingGenes, Preprocessor
from ...errors import DataError
from ...files import PREPROCESSOR_FILE
from ...pipeline import load_run_config, predict
from ...utils.sorting import natural_key
from ..combine import combine
from ..inputs import Source
from .predictions import TransferResult
from .query import prepare_query


@dataclass
class Clock:
    """A local run or an ensemble of saved runs, with no fitting on query data."""

    runs: tuple[Path, ...]
    weights: tuple[float, ...]
    card: dict[str, Any]

    def describe(self) -> dict[str, Any]:
        """Read the model card without deserializing an estimator."""
        return {**self.card, "fits": len(self.runs)}

    def describe_markdown(self) -> str:
        """Summarize intended use, fitted components and evidence limits."""
        card = self.card
        ages = ", ".join(sorted(card["ages"], key=natural_key)) or "unrecorded"
        notes = "".join(f"- **{key}** {value}\n" for key, value in card.get("details", {}).items())
        fits = "1 saved fit" if len(self.runs) == 1 else f"{len(self.runs)} saved fits"
        return f"""# {card["recipe"]}

Target {card["target"]} ({card["units"]}) · {card["task"]} · {fits}

Preprocessing follows the saved {card["preprocessing"]} recipe. Each component stores its
training feature order and scale. Weights are normalized when used. The study manifest records
the individual members.

Training age labels were {ages}.

{notes}
This is a local research artifact. The grouped study scores describe validation-based selection
and do not establish independent transfer performance of the pooled model. Check assay, cell
types, feature identifiers, sample overlap and age support before reuse. No redistribution
license is implied.
"""

    def check_compatibility(
        self,
        data: Source,
        *,
        sample: str | None = None,
        details: Mapping[str, str] | None = None,
        important: Sequence[str] = (),
        **reader: Any,
    ) -> dict[str, Any]:
        """Audit identifiers, gene coverage, domain annotations and age support."""
        _, check = prepare_query(
            self.runs, self.card, data, sample, details or {}, important, reader
        )
        return check

    def apply(
        self,
        data: Source,
        *,
        sample: str | None = None,
        details: Mapping[str, str] | None = None,
        important: Sequence[str] = (),
        missing_genes: MissingGenes = "error",
        device: str = "auto",
        **reader: Any,
    ) -> TransferResult:
        """Apply the saved feature transforms and models, retaining query annotations."""
        cells, check = prepare_query(
            self.runs, self.card, data, sample, details or {}, important, reader
        )
        if not check["portable"]:
            raise DataError("Missing frozen scVI transform. Refit the correction and clock.")
        if check["corrected"] and check["missing_genes"]:
            raise DataError("All frozen scVI encoder genes are required, even with zero filling.")
        if not check["coverage"] or missing_genes not in ("error", "zero"):
            raise DataError("Check gene identifiers and choose error or zero for missing genes")
        if check["missing_genes"] and missing_genes == "error":
            raise DataError(
                f"{len(check['missing_genes'])} missing genes. Inspect check_compatibility "
                "before zero filling."
            )
        check["missing_policy"] = missing_genes
        if check["scale_mismatch"]:
            raise DataError("This clock expects raw counts. Specify the correct layer.")
        frames = [
            predict(path, cells, device, missing_genes=missing_genes, layer="X")
            for path in self.runs
        ]
        table = combine(frames, self.card["target"], self.weights)
        return TransferResult(
            table,
            self.card["target"],
            self.card["units"],
            sample or self.card.get("sample"),
            "Frozen local clock · " + self.card["recipe"],
            check,
        )

    def predict(self, data: Source, **options: Any) -> pd.DataFrame:
        """Return the aligned cell-level prediction table."""
        return self.apply(data, **options).predictions

    def validate(self, data: Source, **options: Any) -> TransferResult:
        """Score a labelled cohort, requiring independent sample identifiers."""
        result = self.apply(data, **options)
        if result.compatibility["overlap"]:
            raise DataError("Development sample IDs overlap the validation cohort")
        result.tables.update(result._validation_tables())
        return result


def load_clock(path: str | Path, *, sha256: str | None = None) -> Clock:
    """Open a trusted study folder, individual run, or verified Clocksmith archive.

    Classical estimators use joblib. Only load local runs you trust.
    """
    source = Path(path)
    if source.name == "pretrained.json" or (source / "pretrained.json").is_file():
        from ...clocks.pretrained import load_pretrained

        return load_pretrained(path, sha256=sha256)
    if not source.is_dir() and source.name != "clock.json":
        source = fetch_clock(path, sha256=sha256)
    folder = source.parent if source.name == "clock.json" else source
    manifest = folder / "clock.json"
    if manifest.exists():
        card = json.loads(manifest.read_text("utf8"))
        runs = tuple((folder / m["run"]).resolve() for m in card["members"])
        weights = tuple(float(m["weight"]) for m in card["members"])
        if (
            card.get("format") != 1
            or not runs
            or any(
                not d.is_relative_to(folder.resolve()) or not (d / PREPROCESSOR_FILE).is_file()
                for d in runs
            )
        ):
            raise DataError("Incomplete or invalid Clocksmith study manifest")
        # Study manifests also used "X" when no layer was chosen. In that case
        # keep asking for an explicit choice on queries with several matrices.
        if card.get("expression", "X") != "X":
            card["layer"] = card["expression"]
        return Clock(runs, weights, card)
    cfg = load_run_config(folder)
    fit = Preprocessor.load(folder / PREPROCESSOR_FILE)
    card = {
        "recipe": cfg.model.name,
        "target": fit.target,
        "task": fit.task,
        "units": "unspecified",
        "sample": cfg.holdout.group_by,
        "layer": cfg.data.layer,
        "training_samples": [],
        "preprocessing": "run",
        "details": {},
        "ages": list(fit.classes or []),
    }
    return Clock((folder,), (1.0,), card)
