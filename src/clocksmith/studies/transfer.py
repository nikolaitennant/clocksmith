"""Apply trusted local runs and study ensembles to independent cohorts."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .._sorting import natural_key
from ..clocks import fetch_clock
from ..data.prepare import MissingGenes, Preprocessor
from ..data.quality import check_subject_samples, checked_ids
from ..errors import DataError
from ..files import PREPROCESSOR_FILE
from ..pipeline import load_run_config, predict
from .combine import bootstrap_deltas, combine, probability_columns, sample_scores, score
from .engine import Benchmark
from .inputs import Source
from .query import check_folds, check_roles, prepare_query, sample_overlap
from .study import prediction_field


def _group_columns(by: str | Sequence[str] | None) -> Sequence[str]:
    if by is None:
        return ()
    if not isinstance(by, Sequence) or len(by) == 0:
        raise DataError("Supply one or more grouping column names or leave by unset")
    groups = (by,) if isinstance(by, str) else tuple(by)
    if any(not isinstance(name, str) or not name.strip() for name in groups):
        raise DataError("Use non-empty grouping column names")
    if len(set(groups)) != len(groups):
        raise DataError("Use each grouping column only once")
    return groups


@dataclass
class TransferResult:
    """A scored cohort with identity, provenance and comparison tables."""

    predictions: pd.DataFrame
    target: str
    units: str
    sample: str | None
    provenance: str
    compatibility: dict[str, Any] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def value(self) -> str:
        """Name of the native numeric reading, when one exists."""
        if not probability_columns(self.predictions):
            return "predicted"
        expected = f"expected_{self.target}"
        if expected not in self.predictions:
            raise DataError("Age contrasts require regression or numeric ordered ages")
        return expected

    def _sample(self, sample: str | None) -> str:
        key = sample or self.sample
        if key is None or key not in self.predictions:
            raise DataError("Choose a complete sample column")
        check_roles(self.target, key)
        checked_ids(self.predictions[key])
        check_subject_samples(self.predictions, key)
        return key

    def scores(self, *, sample: str | None = None) -> dict[str, float]:
        """Measure descriptive performance against observed ages."""
        key = self._sample(sample)
        check_folds(self.predictions, key)
        return score(self.predictions, self.target, key)

    def _scored_samples(self, sample: str | None = None) -> tuple[str, pd.DataFrame]:
        key = self._sample(sample)
        check_folds(self.predictions, key)
        return key, sample_scores(self.predictions, self.target, key)

    def age_errors(
        self,
        *,
        cuts: Sequence[float] = (),
        by: str | Sequence[str] | None = None,
        sample: str | None = None,
        compare_shared: bool = False,
        shared_by: str | Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Summarize signed and absolute age errors with one vote per sample.

        Average predictions within each sample first. Positive mean error
        means estimates were too old. Split by observed age with increasing
        cut points in the target units. A value equal to a cut starts the next
        band. Group by a sample annotation or a combination such as
        ``by=["site", "batch"]``. One annotation gives a ``group`` column.
        Multiple annotations keep their names and form joint groups.

        With ``compare_shared=True``, assign each sample the mean prediction
        for its group (or the whole cohort) before applying age cuts.
        ``shared_mae`` measures error for that shared prediction. Positive
        ``mae_saved`` means individual estimates reduced absolute error.
        This retrospective comparison depends on the samples being evaluated.

        To report one row per age band across groups, use ``shared_by``
        instead of ``by``. This also enables the comparison. Each sample
        keeps its group's shared prediction. ``singletons`` counts samples
        with no other member in their reference group across all ages.

        Only occupied groups are returned. No model or age correction is fit.
        For numeric age classes, estimates are probability-weighted ages.
        """
        from .calibration import grouped_errors

        key, units = self._scored_samples(sample)
        pooled = shared_by is not None
        if pooled and by is not None:
            raise DataError("Use by for separate group rows or shared_by for pooled errors")
        groups = _group_columns(shared_by if pooled else by)
        compare_shared = compare_shared or pooled
        if compare_shared and any(
            name in (self.target, key) or prediction_field(name) for name in groups
        ):
            raise DataError(
                "Use a group such as study site for the shared prediction. "
                "Use cuts to report errors by observed age."
            )
        return grouped_errors(units, self.predictions, key, cuts, groups, compare_shared, pooled)

    def _validation_tables(self) -> dict[str, pd.DataFrame]:
        _, samples = self._scored_samples()
        return {
            "samples": samples.reset_index(),
            "performance": pd.DataFrame([self.scores()]),
        }

    def _cell_count(self, requested: str | None) -> str | None:
        if self.compatibility.get("aggregation", {}).get("by_cell_type"):
            if requested not in (None, "n_cells"):
                raise DataError("Use the recorded n_cells for a pseudobulk clock.")
            return "n_cells"
        return requested

    def compare(
        self,
        treatment: str,
        reference: str,
        *,
        within: Sequence[str] = (),
        sample: str | None = None,
        cell_count: str | None = None,
    ) -> pd.DataFrame:
        """Compare independent sample means in matched strata."""
        from .analysis import matched

        result = matched(
            self.predictions,
            treatment,
            reference,
            self._sample(sample),
            self.value,
            within,
            self._cell_count(cell_count),
        )
        self.tables["matched"] = result
        return result

    def composition(
        self,
        treatment: str,
        reference: str,
        *,
        cell_type: str,
        cell_count: str | None = None,
        within: Sequence[str] = (),
        sample: str | None = None,
    ) -> pd.DataFrame:
        """Weight retained cells within each subject, then give subjects equal weight."""
        from .analysis import composition

        result = composition(
            self.predictions,
            treatment,
            reference,
            self._sample(sample),
            self.value,
            within,
            cell_type,
            self._cell_count(cell_count),
        )
        self.tables["composition"] = result
        return result

    def calibration(
        self,
        reference: pd.Series | np.ndarray,
        *,
        sample: str | None = None,
        group: str | None = None,
        by: str | None = None,
    ) -> pd.DataFrame:
        """Compare native, linear and bounded readings on held-out controls.

        Hold out entire dates with group. Use by to check native age ordering
        within each sex or another sample-level annotation. Inspect
        tables["calibration_summary"] for coverage and paired errors.
        """
        from .analysis import _require, calibration_review
        from .calibration import age_order, calibration_tables

        unit = self._sample(sample)
        result = calibration_review(
            self.predictions, self.target, unit, self.value, reference, group
        )
        ref = self.predictions.loc[np.asarray(reference, dtype=bool)]
        if by is not None:
            _require(ref, [by])
        order = age_order(result, ref, unit, by)
        self.tables.update(calibration_tables(result))
        self.tables["control_order"] = order
        self.tables["calibration"] = result
        return result

    def prediction_intervals(
        self,
        calibration: pd.Series | np.ndarray,
        *,
        coverage: float = 0.9,
        sample: str | None = None,
    ) -> pd.DataFrame:
        """Return sample-level split conformal intervals for a fixed clock.

        Select independent, exchangeable calibration samples with a boolean
        mask. Keep them outside training, preprocessing, selection and any age
        mapping. Other samples receive intervals around their mean readings.
        Numeric class probabilities use expected age. Coverage is marginal,
        with no guarantee for a subgroup or a change of population.
        """
        from .calibration import conformal_intervals

        if self.compatibility.get("overlap"):
            raise DataError("Remove training samples before interval calibration")
        result = conformal_intervals(
            self.predictions, self.target, self._sample(sample), self.value, calibration, coverage
        )
        self.tables["prediction_intervals"] = result
        return result

    def publication_report(self, output: str | Path = "results/transfer") -> Path:
        """Export a self-contained transfer report including any analyses just run."""
        from .report import write_transfer

        if {"performance", "samples"}.intersection(self.tables):
            for name, current in self._validation_tables().items():
                if name not in self.tables or not current.equals(self.tables[name]):
                    raise DataError(
                        "The saved scores and current predictions differ. Run validate again "
                        "before exporting."
                    )
        return write_transfer(self, Path(output))


def import_predictions(
    table: pd.DataFrame,
    *,
    target: str,
    sample: str,
    units: str,
    provenance: str,
    classes: Sequence[str] | None = None,
    expected_ids: Sequence[str] | None = None,
    training_samples: Sequence[str] = (),
) -> TransferResult:
    """Read external estimates or probabilities as explicitly labelled descriptive results."""
    if (
        not table.columns.is_unique
        or not units.strip()
        or not provenance.strip()
        or not target.strip()
        or sample not in table
        or not sample.strip()
    ):
        raise DataError(
            "Supply unique columns, units, target, sample IDs and source or fold provenance"
        )
    check_roles(target, sample)
    checked_ids(table.index.to_series(), "observation IDs")
    if expected_ids is not None and (
        len(expected_ids) != len(table) or set(expected_ids) != set(table.index)
    ):
        raise DataError("Prediction IDs differ from the requested observations")
    if sample_overlap(table[sample], pd.Series(training_samples, dtype=object)):
        raise DataError("Training samples overlap the external cohort")
    cols = probability_columns(table)
    requested = ["probability_" + str(c) for c in classes] if classes is not None else []
    if set(cols) != set(requested) or len(requested) != len(cols):
        raise DataError("Declare the exact class labels in probability order")
    arranged = table[[k for k in table if k not in cols] + requested]
    return TransferResult(
        combine([arranged], target), target, units, sample, "Imported, unverified · " + provenance
    )


def _check_alignment(results: Sequence[TransferResult]) -> TransferResult:
    """Validate shared observations and their labels before pooling or comparing."""
    if not results:
        raise DataError("No components supplied")
    first = results[0]
    labels = (first.units, first.target, first.sample)
    for r in results:
        if (
            (r.units, r.target, r.sample) != labels
            or not isinstance(r.units, str)
            or r.units.strip() in {"", "unspecified"}
        ):
            raise DataError("Declare a common target, sample column and age units")
        table = r.predictions
        if isinstance(table.index, pd.RangeIndex):
            raise DataError("Set explicit observation IDs before pairing clocks")
        if (
            not table.index.is_unique
            or table.index.hasnans
            or not table.columns.is_unique
            or len(table) != len(first.predictions)
            or not first.predictions.index.isin(table.index).all()
        ):
            raise DataError("Predictions need unique, identical observation IDs and unique columns")
        checked_ids(table.index.to_series(), "observation IDs")
        if r.sample is not None:
            r._sample(None)
        if set(probability_columns(table)) != set(probability_columns(first.predictions)):
            raise DataError("Cannot mix targets, class labels, regression and probabilities")
        fields = [first.target, first.sample, "clocksmith_fold", "fold"]
        # Pooled row numbers can agree even when the underlying cell types differ.
        if first.compatibility.get("pooled_by") != r.compatibility.get("pooled_by"):
            raise DataError("Compare clocks with the same aggregation and cell type columns")
        pooled = first.compatibility.get("pooled_by", ())
        if not set(pooled).issubset(table):
            raise DataError("Missing pooling annotations. Keep the original profile columns.")
        fields.extend(pooled)
        for field_name in fields:
            if (
                field_name
                and (field_name in first.predictions or field_name in r.predictions)
                and (
                    field_name not in first.predictions
                    or field_name not in r.predictions
                    or not first.predictions[field_name].equals(
                        table[field_name].reindex(first.predictions.index)
                    )
                )
            ):
                raise DataError(f"Incompatible {field_name} annotations or fold membership")
    check_folds(first.predictions, first.sample)
    return first


def _comparison_input(result: TransferResult | Benchmark) -> TransferResult:
    """Read a grouped study's outer predictions, checking them against its plan."""
    if isinstance(result, TransferResult):
        return result
    if not isinstance(result, Benchmark):
        raise DataError("Pass a completed benchmark or a transfer result for each clock")
    plan = result.plan
    study = plan.study
    sample = study.sample
    table = result.predictions
    obs = study.cells.obs
    if (
        sample is None
        or not table.index.is_unique
        or not table.columns.is_unique
        or len(table) != len(obs)
        or not obs.index.isin(table.index).all()
        or not {sample, study.age, "clocksmith_fold", "clocksmith_model"} <= set(table)
    ):
        raise DataError("Compare the complete held-out predictions from each grouped study")
    pooled_by = []
    if study.aggregation:
        pooled_by.append("n_cells")
        if study.aggregation["by_cell_type"] and study.cell_type:
            pooled_by.append(study.cell_type)
    expected = obs.loc[table.index, [sample, study.age, *pooled_by]]
    for key in expected:
        if key not in table or not table[key].astype(str).equals(expected[key].astype(str)):
            raise DataError(f"Held-out {key} values differ from the study")
    classes = set()
    if plan.task == "classification":
        classes = {"probability_" + label for label in obs[study.age].astype(str).unique()}
    if classes != set(probability_columns(table)):
        raise DataError("Held-out probabilities differ from the planned task or age classes")
    folds = {unit: f.number for f in plan.folds for unit in f.test}
    if not table["clocksmith_fold"].equals(expected[sample].astype(str).map(folds)):
        raise DataError("Held-out predictions differ from the planned test folds")
    choices = result.choices
    allowed = set(plan.variants) | ({"ensemble"} if plan.weights else set())
    if (
        not {"fold", "selected"} <= set(choices)
        or not choices["fold"].is_unique
        or set(choices["fold"]) != set(folds.values())
        or not set(choices["selected"]) <= allowed
        or not table["clocksmith_model"].equals(
            table["clocksmith_fold"].map(choices.set_index("fold")["selected"])
        )
    ):
        raise DataError("Held-out predictions differ from the selected recipes")
    method = next(iter(plan.variants)) if len(plan.variants) == 1 else "validation selection"
    result_info = {"pooled_by": pooled_by} if pooled_by else {}
    return TransferResult(
        table, study.age, study.units, sample, f"Grouped test folds · {method}", result_info
    )


def compare_clocks(
    results: Mapping[str, TransferResult | Benchmark],
    *,
    reference: str,
    seed: int = 42,
    repeats: int = 2000,
) -> pd.DataFrame:
    """Compare clocks on identical held-out observations and samples.

    Supply one grouped benchmark per fixed recipe, or predictions for the
    same external cohort. A multi-model benchmark contributes the predictions
    of the validation winner in each fold. Its score measures model selection.

    The primary metric is accuracy per sample for classification and absolute
    error of each sample mean for regression. Delta is the equal-sample average
    of candidate minus reference. Positive favors higher accuracy and negative
    favors lower error. Intervals resample paired samples conditional on the fits.
    They assume independent samples and cannot validate training provenance.
    """
    if len(results) < 2 or reference not in results or repeats < 1:
        raise DataError("Choose at least two clocks, a named reference and positive repeats")
    inputs = {name: _comparison_input(result) for name, result in results.items()}
    base = _check_alignment([inputs[reference], *(v for k, v in inputs.items() if k != reference)])
    sample = base._sample(None)
    table = base.predictions
    columns = probability_columns(table)
    metric = "accuracy" if columns else "mae"
    direction = 1 if columns else -1
    paired = {}
    rows: dict[str, dict[str, Any]] = {}
    for name, result in inputs.items():
        if result.compatibility.get("overlap"):
            raise DataError(f"{name} contains samples used in training")
        # Recompute class calls in the reference label order, including exact ties.
        data = result.predictions.reindex(table.index)
        if columns:
            data = data[[c for c in data if c not in columns] + columns]
        clean = combine([data], base.target)
        scores = score(clean, base.target, sample)
        per_unit = sample_scores(clean, base.target, sample)[metric]
        if not np.isfinite(per_unit).all():
            raise DataError("Sample scores must be finite")
        paired[name] = per_unit
        worst = str((direction * per_unit).idxmin())
        rows[name] = dict(
            **scores,
            observations=len(clean),
            samples=len(per_unit),
            worst_sample=worst,
            worst_score=per_unit.loc[worst],
            metric="unit_" + metric,
            reference=reference,
            provenance=result.provenance,
        )
    differences = pd.DataFrame(paired).sub(paired[reference], axis=0)
    intervals = bootstrap_deltas(differences, seed=seed, repeats=repeats)
    for name in results:
        values = differences[name]
        rows[name].update(
            delta=values.mean(),
            lower=intervals[name].iloc[0],
            upper=intervals[name].iloc[1],
            wins=int((direction * values > 0).sum()),
            ties=int((values == 0).sum()),
            losses=int((direction * values < 0).sum()),
        )
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("clock")


def ensemble(
    results: Sequence[TransferResult], weights: Sequence[float] | None = None
) -> TransferResult:
    """Pool same-unit external predictions with strict identity and metadata checks."""
    first = _check_alignment(results)
    # Pooling carries the first table's annotations into downstream contrasts.
    # Every component must agree, including on which annotations are present.
    base = first.predictions
    outputs = {"predicted", "disagreement", f"expected_{first.target}", *probability_columns(base)}
    for result in results[1:]:
        other = result.predictions
        for name in base.columns.union(other.columns, sort=False):
            if name in outputs:
                continue
            if (
                name not in base
                or name not in other
                or not base[name].equals(other[name].reindex(base.index))
            ):
                raise DataError(f"Incompatible ensemble annotation {name!r}. Align metadata by ID.")
    audit = first.compatibility.get("aggregation")
    if any(r.compatibility.get("aggregation") != audit for r in results):
        raise DataError("Ensemble inputs must agree on cell aggregation and retained profiles.")
    merged = combine([r.predictions for r in results], first.target, weights)
    check: dict[str, Any] = {
        "overlap": sorted({s for r in results for s in r.compatibility.get("overlap", [])})
    }
    if audit:
        check.update(aggregation=dict(audit), rows=len(base), samples=base[first.sample].nunique())
        if "pooled_by" in first.compatibility:
            check["pooled_by"] = list(first.compatibility["pooled_by"])
    return TransferResult(
        merged,
        first.target,
        first.units,
        first.sample,
        "Ensemble · " + " + ".join(r.provenance for r in results),
        compatibility=check,
    )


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
        from ..pretrained import load_pretrained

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
