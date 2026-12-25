"""Score and interpret predictions for an external cohort."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...data.quality import check_subject_samples, checked_ids
from ...errors import DataError
from ..combine import combine, probability_columns, sample_scores, score
from ..study import prediction_field
from .query import check_folds, check_roles, sample_overlap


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
        check_subject_samples(self.predictions, key, subject=self.sample)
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
        from ..calibration import grouped_errors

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
        from ..analysis import matched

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
        from ..analysis import composition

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
        from ..analysis import _require, calibration_review
        from ..calibration import age_order, calibration_tables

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
        from ..calibration import conformal_intervals

        if self.compatibility.get("overlap"):
            raise DataError("Remove training samples before interval calibration")
        result = conformal_intervals(
            self.predictions, self.target, self._sample(sample), self.value, calibration, coverage
        )
        self.tables["prediction_intervals"] = result
        return result

    def publication_report(self, output: str | Path = "results/transfer") -> Path:
        """Export a self-contained transfer report including any analyses just run."""
        from ..report import write_transfer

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
