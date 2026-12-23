"""Apply trusted local runs and study ensembles to independent cohorts."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from ..clocks import fetch_clock
from ..data.prepare import MissingGenes, Preprocessor
from ..data.quality import _blocks, checked_ids
from ..errors import DataError
from ..files import PREPROCESSOR_FILE
from ..frozen import TRANSFORM, required_genes
from ..pipeline import load_run_config, predict
from .combine import bootstrap_deltas, combine, probability_columns, sample_scores, score
from .inputs import Source, cell_quality, explicit_source, pseudobulk, read_data
from .study import prediction_field, reject_predictions


def _empty_profiles(cells: ad.AnnData, genes: set[str], total_counts: pd.Series) -> tuple[int, int]:
    """Count empty rows before and after restricting the query to clock inputs."""
    empty = int(total_counts.eq(0).sum())
    matched = cells.var_names.isin(genes)
    if matched.all():
        return empty, empty
    aligned = sum(
        int(np.count_nonzero(np.diff(block.indptr) == 0)) for _, block in _blocks(cells[:, matched])
    )
    return empty, aligned


def _check_roles(target: str, sample: str) -> None:
    if target == sample or prediction_field(target) or prediction_field(sample):
        raise DataError("Use separate metadata columns for observed ages and sample IDs")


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
        _check_roles(self.target, key)
        checked_ids(self.predictions[key])
        return key

    def scores(self, *, sample: str | None = None) -> dict[str, float]:
        """Measure descriptive performance against observed ages."""
        key = self._sample(sample)
        _check_folds(self.predictions, key)
        return score(self.predictions, self.target, key)

    def _validation_tables(self) -> dict[str, pd.DataFrame]:
        samples = sample_scores(self.predictions, self.target, self._sample(None))
        return {
            "samples": samples.reset_index(),
            "performance": pd.DataFrame([self.scores()]),
        }

    def compare(
        self,
        treatment: str,
        reference: str,
        *,
        within: Sequence[str] = (),
        sample: str | None = None,
    ) -> pd.DataFrame:
        """Compare independent sample means in matched strata."""
        from .analysis import matched

        result = matched(
            self.predictions, treatment, reference, self._sample(sample), self.value, within
        )
        self.tables["matched"] = result
        return result

    def composition(
        self,
        treatment: str,
        reference: str,
        *,
        cell_type: str,
        within: Sequence[str] = (),
        sample: str | None = None,
    ) -> pd.DataFrame:
        """Report whole tissue, within-type and fixed-composition contrasts."""
        from .analysis import composition

        result = composition(
            self.predictions,
            treatment,
            reference,
            self._sample(sample),
            self.value,
            within,
            cell_type,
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


def _overlap(samples: pd.Series, training: pd.Series) -> list[str]:
    """Catch integral IDs promoted to floats by a tabular reader, preserving text IDs."""
    observed = set(checked_ids(samples))
    known = set(checked_ids(training, "training sample IDs"))
    shared = observed & known
    # A CSV reader can turn donor 7 into 7.0. Only check alternative spellings
    # for numeric input. Explicit strings such as "007" stay distinct.
    for values, other in ((samples, known), (training, observed)):
        if not other:
            continue
        for value in values.unique():
            if isinstance(value, (int, np.integer)) or (
                isinstance(value, (float, np.floating)) and value.is_integer()
            ):
                integer = str(int(value))
                shared.update(other.intersection((integer, integer + ".0")))
    return sorted(shared)


def _pooled_query(
    cells: ad.AnnData,
    card: dict[str, Any],
    sample: str,
    prepared: bool,
    keep: Sequence[str],
) -> tuple[ad.AnnData, dict[str, Any]]:
    """Apply the fitted grouping rule and count exclusions before discarding cells."""
    rule = card["aggregation"]
    minimum = rule["min_cells"]
    by = [card["cell_type"]] if rule["by_cell_type"] else []
    fields = [sample, *by]
    for name in fields:
        if name not in cells.obs:
            raise DataError(f"Pseudobulk requires the query column {name!r}")
        checked_ids(cells.obs[name], f"IDs in '{name}'")
    audit = {
        **rule,
        "preaggregated": prepared,
        "input_samples": None,
        "input_profiles": None,
        "input_cells": None,
        "excluded_cells": None,
    }
    if prepared:
        if cells.obs.duplicated(fields).any():
            raise DataError(
                f"aggregated=True requires one row per {fields}. Supply cells without it."
            )
        if minimum > 1 and "n_cells" not in cells.obs:
            raise DataError(f"Supply n_cells to verify the {minimum}-cell minimum.")
        if "n_cells" in cells.obs:
            counts = pd.to_numeric(cells.obs["n_cells"], errors="coerce").to_numpy(
                dtype=float, na_value=np.nan
            )
            if not np.isfinite(counts).all() or (counts % 1 != 0).any() or (counts < minimum).any():
                raise DataError(f"Each pooled row needs an integer n_cells of at least {minimum}.")
        return cells, audit
    target = [card["target"]] if card["target"] in cells.obs else []
    pooled = pseudobulk(cells, sample=sample, by=by, keep=[*target, *keep], min_cells=minimum)
    audit.update(
        input_samples=int(cells.obs[sample].nunique()),
        input_profiles=len(cells.obs[fields].drop_duplicates()),
        input_cells=cells.n_obs,
        excluded_cells=cells.n_obs - int(pooled.obs.n_cells.sum()),
    )
    return pooled, audit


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
    _check_roles(target, sample)
    checked_ids(table.index.to_series(), "observation IDs")
    if expected_ids is not None and (
        len(expected_ids) != len(table) or set(expected_ids) != set(table.index)
    ):
        raise DataError("Prediction IDs differ from the requested observations")
    if _overlap(table[sample], pd.Series(training_samples, dtype=object)):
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
    for r in results:
        if (r.units, r.target, r.sample) != (
            first.units,
            first.target,
            first.sample,
        ) or r.units == "unspecified":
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
        for field_name in [first.target, first.sample, "clocksmith_fold", "fold"]:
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
    _check_folds(first.predictions, first.sample)
    return first


def _check_folds(table: pd.DataFrame, sample: str | None) -> None:
    """Identical fold columns can still split a donor across training and test."""
    for fold in ("clocksmith_fold", "fold"):
        if fold not in table:
            continue
        if table[fold].isna().any() or table[fold].astype(str).str.strip().eq("").any():
            raise DataError(f"Every sample must have a single complete {fold} label")
        if (
            sample is not None
            and table.groupby(table[sample], observed=True)[fold].nunique().gt(1).any()
        ):
            raise DataError(f"Every sample must have a single complete {fold} label")


def compare_clocks(
    results: Mapping[str, TransferResult], *, reference: str, seed: int = 42, repeats: int = 2000
) -> pd.DataFrame:
    """Compare fixed clocks on identical held-out observations and samples.

    The primary metric is accuracy per sample for classification and absolute
    error of each sample mean for regression. Delta is the equal-sample average
    of candidate minus reference. Positive favors higher accuracy and negative
    favors lower error. Intervals resample paired samples conditional on the fits.
    They assume independent samples and cannot validate training provenance.
    """
    if len(results) < 2 or reference not in results or repeats < 1:
        raise DataError("Choose at least two clocks, a named reference and positive repeats")
    base = _check_alignment(
        [results[reference], *(v for k, v in results.items() if k != reference)]
    )
    sample = base._sample(None)
    table = base.predictions
    columns = probability_columns(table)
    metric = "accuracy" if columns else "mae"
    direction = 1 if columns else -1
    paired = {}
    rows: dict[str, dict[str, Any]] = {}
    for name, result in results.items():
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
    merged = combine([r.predictions for r in results], first.target, weights)
    overlap = sorted({s for r in results for s in r.compatibility.get("overlap", [])})
    return TransferResult(
        merged,
        first.target,
        first.units,
        first.sample,
        "Ensemble · " + " + ".join(r.provenance for r in results),
        compatibility={"overlap": overlap},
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
        return f"""# {card["recipe"]}

Target {card["target"]} ({card["units"]}) · {card["task"]} · {len(self.runs)} saved fits

Preprocessing follows the saved {card["preprocessing"]} recipe. Each component stores its
training feature order and scale. Weights are normalized when used. The study manifest records
the individual members.

Training age labels were {", ".join(card["ages"]) or "unrecorded"}. The supplied study
annotations were {json.dumps(card.get("details", {}), ensure_ascii=False)}.

This is a local research artifact. The grouped study scores describe validation-based selection
and do not establish independent transfer performance of the pooled model. Check assay, cell
types, feature identifiers, sample overlap and age support before reuse. No redistribution
license is implied.
"""

    def _features(self, prep: list[Preprocessor]) -> tuple[set[str], bool]:
        genes = set().union(*(set(fit.genes) for fit in prep))
        portable = True
        for path, fit in zip(self.runs, prep, strict=True):
            if fit.layer:
                if (path / TRANSFORM).is_file():
                    genes.update(required_genes(path))
                else:
                    portable = False
        return genes, portable

    def _query(
        self,
        source: Source,
        sample: str | None,
        details: Mapping[str, str],
        important: Sequence[str],
        reader: dict[str, Any],
    ) -> tuple[ad.AnnData, dict[str, Any]]:
        prepared = reader.pop("aggregated", False)
        keep = reader.pop("keep", ())
        layer = reader.get("layer")
        cells = read_data(explicit_source(source, layer), **reader)
        reject_predictions(cells.obs)
        data = self.card
        key = sample or data.get("sample")
        if sample is not None and sample not in cells.obs:
            raise DataError(f"Query sample column {sample!r} was not found.")
        overlap = []
        # Check the full incoming roster, including samples below the pooling minimum.
        if key is not None and key in cells.obs:
            _check_roles(data["target"], key)
            _check_folds(cells.obs, key)
            overlap = _overlap(cells.obs[key], pd.Series(data["training_samples"], dtype=object))
        aggregation = None
        if not isinstance(prepared, bool) or (prepared and not data.get("aggregation")):
            raise DataError("Use aggregated=True only with a pseudobulk clock and pooled rows.")
        if data.get("aggregation"):
            if not key or key not in cells.obs:
                raise DataError("Pseudobulk clock needs query sample identifiers")
            cells, aggregation = _pooled_query(cells, data, key, prepared, keep)
        check = self._compatibility(cells, key, details, important, overlap)
        check["layer"] = layer or "X"
        if aggregation is not None:
            check["aggregation"] = aggregation
            if aggregation["excluded_cells"]:
                check["warnings"].append(
                    f"The {aggregation['min_cells']}-cell minimum excluded "
                    f"{aggregation['excluded_cells']} cells before scoring."
                )
        return cells, check

    def _compatibility(
        self,
        cells: ad.AnnData,
        key: str | None,
        details: Mapping[str, str],
        important: Sequence[str],
        overlap: list[str],
    ) -> dict[str, Any]:
        prep = [Preprocessor.load(d / PREPROCESSOR_FILE) for d in self.runs]
        genes, portable = self._features(prep)
        missing = sorted(genes - set(cells.var_names))
        important = [important] if isinstance(important, str) else important
        data = self.card
        age = data["target"]
        ages = pd.to_numeric(data["ages"], errors="coerce")
        outside = None
        if len(ages) and np.isfinite(ages).all() and age in cells.obs:
            query = pd.to_numeric(cells.obs[age], errors="coerce")
            outside = int((~query.between(min(ages), max(ages))).sum())
        mismatches = {
            k: [v, details[k]]
            for k, v in data["details"].items()
            if k in details and details[k] != v
        }
        warnings = []
        qc = cell_quality(cells, None, mito_prefix=None)
        empty, empty_aligned = _empty_profiles(cells, genes, qc.total_counts)
        if empty_aligned:
            warnings.append(f"{empty_aligned} rows have no expression in any matched clock gene.")
        fractional = bool(qc.fractional.any())
        incompatible = fractional and data["preprocessing"] in {"raw", "log", "auto"}
        if incompatible:
            warnings.append("Fractional values detected where the clock expects raw counts.")
        if not data.get("training_samples"):
            warnings.append("Training IDs unavailable. Check sample independence manually.")
        elif key is None or key not in cells.obs:
            warnings.append("Query sample IDs unavailable. Check sample independence manually.")
        if missing:
            warnings.append(
                f"{len(missing)} required genes are absent. Coverage alone cannot tell you "
                "how much predictions will change. If you have the original benchmark, "
                "run panel_sensitivity on the available genes before zero filling."
            )
        if overlap:
            warnings.append("Sample identifiers occur in the development cohort.")
        if mismatches:
            warnings.append("Study annotations differ. Check domain and feature identity.")
        if outside:
            warnings.append(f"{outside} rows lack age support or numeric labels.")
        if not portable:
            warnings.append("Missing frozen scVI transform. Refit this clock for raw queries.")
        elif any(fit.layer for fit in prep):
            incompatible = fractional
            warnings.append(
                "Frozen scVI uses raw counts and requires the complete encoder gene set."
            )
        return {
            "rows": cells.n_obs,
            "samples": int(cells.obs[key].nunique()) if key in cells.obs else None,
            "required_genes": len(genes),
            "fractional_expression": fractional,
            "scale_mismatch": incompatible,
            "zero_profiles": empty,
            "zero_model_profiles": empty_aligned,
            "training_ages": data["ages"],
            "units": data["units"],
            "coverage": 1 - len(missing) / len(genes),
            "missing_genes": missing,
            "missing_important": sorted(set(missing) & set(important)),
            "overlap": overlap,
            "outside_age_support": outside,
            "mismatches": mismatches,
            "training": data["details"],
            "unverified_fields": sorted(set(data["details"]) - set(details)),
            "corrected": any(fit.layer for fit in prep),
            "portable": portable,
            "warnings": warnings,
        }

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
        _, check = self._query(data, sample, details or {}, important, reader)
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
        cells, check = self._query(data, sample, details or {}, important, reader)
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
        frames = [predict(path, cells, device, missing_genes=missing_genes) for path in self.runs]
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
        return Clock(runs, weights, card)
    cfg = load_run_config(folder)
    fit = Preprocessor.load(folder / PREPROCESSOR_FILE)
    card = {
        "recipe": cfg.model.name,
        "target": fit.target,
        "task": fit.task,
        "units": "unspecified",
        "sample": cfg.holdout.group_by,
        "training_samples": [],
        "preprocessing": "run",
        "details": {},
        "ages": list(fit.classes or []),
    }
    return Clock((folder,), (1.0,), card)
