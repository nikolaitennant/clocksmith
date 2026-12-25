"""Synthetic cases where the measurement unit differs from the independent unit."""

import numpy as np
import pandas as pd
import pytest

import clocksmith as cs
from clocksmith.studies.controls import _features
from tests.conftest import make_adata


def libraries(field="animal_id"):
    cells = make_adata(60)
    cells.obs["age"] = np.repeat([1, 2], 30)
    cells.obs["sex"] = "female"
    cells.obs[field] = np.repeat(["mouse-1", "mouse-2"], 30)
    cells.obs["library"] = np.repeat(list("abcdef"), 10)
    return cells


@pytest.mark.parametrize("field", ["animal_id", "subject_id", "mouse_id", "patient", "donor_id"])
def test_library_is_not_chosen_over_a_possible_subject(field):
    cells = libraries(field)
    with pytest.raises(cs.DataError, match="Several possible sample"):
        cs.prepare(cells)
    with pytest.raises(cs.DataError, match="three independent"):
        cs.plan(cs.prepare(cells, sample=field), models=["ridge"])


@pytest.mark.parametrize("bulk", [True, False])
def test_repeated_animals_cannot_cross_library_partitions(bulk):
    study = cs.prepare(libraries(), sample="library")
    with pytest.raises(cs.DataError, match="animal_id"):
        cs.plan(study.bulk() if bulk else study, models=["ridge"])


def test_standalone_pooling_checks_donors_before_dropping_metadata():
    cells = libraries()
    with pytest.raises(cs.DataError, match="animal_id"):
        cs.pseudobulk(cells, sample="library", keep=["age"])
    by_library = cs.pseudobulk(cells, sample="animal_id", by=["library"], keep=["age"])
    assert by_library.n_obs == 6
    assert by_library.obs.animal_id.nunique() == 2
    # A library that contributes no retained cells cannot split its donor.
    trimmed = cells[cells.obs.library.isin(["a", "d"]) | (np.arange(len(cells)) == 10)]
    pooled = cs.pseudobulk(trimmed, sample="library", min_cells=2)
    assert set(pooled.obs.library) == {"a", "d"}


def test_expression_tests_cannot_treat_technical_libraries_as_donors():
    cells = libraries()
    kwargs = {"by": "age", "reference": "1"}
    with pytest.raises(cs.DataError, match="animal_id"):
        cs.differential_expression(cells, sample="library", **kwargs)
    effects = cs.differential_expression(cells, sample="animal_id", **kwargs)
    assert effects.samples.eq(1).all()
    assert effects.reference_samples.eq(1).all()
    assert effects[["p", "q"]].isna().all().all()
    cells.obs.loc[cells.obs_names[0], "animal_id"] = "mouse-1 "
    with pytest.raises(cs.DataError, match="whitespace"):
        cs.differential_expression(cells, sample="animal_id", **kwargs)


def test_distinct_libraries_from_one_animal_do_not_become_inner_tuning_units():
    cells = libraries()
    cells.obs["animal_id"] = np.repeat(list("abcdef"), 10)
    cells.obs["library"] = np.repeat([f"lib{i}" for i in range(12)], 5)
    groups = [[f"lib{j}" for j in (i, i + 1, i + 6, i + 7)] for i in (0, 2, 4)]
    with pytest.raises(cs.DataError, match="animal_id"):
        cs.plan(cs.prepare(cells, sample="library"), models=["ridge"], folds=groups)
    plan = cs.plan(cs.prepare(cells, sample="animal_id"), models=["ridge"])
    assert len(plan.folds) == 3
    assert all(len(fold.test) == 2 for fold in plan.folds)


def test_a_bridge_connects_age_groups_across_batches():
    cells = make_adata(80)
    cells.obs["age"] = np.repeat([1, 2, 3, 4], 20)
    cells.obs["batch"] = np.repeat(["a", "b"], 40)
    assert any("disconnected" in w for w in cs.prepare(cells).check.warnings)
    cells.obs.loc["cell_39", "batch"] = "b"
    assert not any("disconnected" in w for w in cs.prepare(cells).check.warnings)


def test_an_isolated_middle_age_does_not_mask_a_disconnected_contrast():
    cells = make_adata(50)
    cells.obs["age"] = np.repeat([1, 2, 3, 4, 5], 10)
    cells.obs["batch"] = np.repeat(["A", "A", "C", "B", "B"], 10)
    warnings = cs.prepare(cells).check.warnings
    assert any("isolates age 3" in w for w in warnings)
    assert any("disconnected" in w for w in warnings)


def test_control_uses_cell_fractions_even_after_summing_profiles():
    cells = make_adata(60)
    cells.obs["animal"] = np.repeat(list("abcdef"), 10)
    cells.obs["age"] = np.repeat([1, 2], 30)
    cells.obs["sex"] = "female"
    cells.obs["type"] = list(("A" * 9 + "B") * 3 + ("A" + "B" * 9) * 3)
    study = cs.prepare(cells, cell_type="type")
    raw, bulk = [
        _features(cs.plan(s, models=["ridge"]))[1]["composition"]
        for s in (study, study.bulk(by_cell_type=True))
    ]
    pd.testing.assert_frame_equal(raw, bulk)
    assert bulk.loc["a", "A"] == pytest.approx(0.9)


def type_predictions():
    frame = pd.DataFrame(
        {
            "sample": list("aabbccdd"),
            "type": ["A", "B"] * 4,
            "arm": ["control"] * 4 + ["treated"] * 4,
            "predicted": [10, 20, 10, 20, 12, 16, 12, 16],
            "n_cells": [9, 1, 90, 10, 1, 9, 1, 9],
        }
    )
    return cs.import_predictions(
        frame, sample="sample", target="age", units="days", provenance="simulated"
    )


def test_standardizing_profiles_matches_the_expanded_cell_table():
    profiles = type_predictions()
    table = profiles.predictions
    expanded = (
        table.loc[table.index.repeat(table.n_cells)].drop(columns="n_cells").reset_index(drop=True)
    )
    cells = cs.import_predictions(
        expanded, sample="sample", target="age", units="days", provenance="simulated"
    )
    expected = cells.composition("arm", "control", cell_type="type")
    actual = profiles.composition("arm", "control", cell_type="type", cell_count="n_cells")
    np.testing.assert_allclose(actual.difference, expected.difference)
    assert actual.loc[actual.analysis.eq("standardized"), "difference"].item() == pytest.approx(1.4)
    assert actual.loc[actual.analysis.eq("observed"), "difference"].item() == pytest.approx(4.6)


def test_ensembling_identical_clocks_preserves_the_weighting_and_the_report(tmp_path):
    result = type_predictions()
    result.predictions.index = list("abcdefgh")
    result.compatibility["aggregation"] = {"by_cell_type": True, "preaggregated": True}
    combined = cs.ensemble([result, result])
    contrast = combined.compare("arm", "control")
    assert contrast["difference"].item() == pytest.approx(4.6)
    effects = combined.composition("arm", "control", cell_type="type")
    fixed = effects.loc[effects.analysis.eq("standardized")]
    assert fixed.difference.item() == pytest.approx(1.4)
    assert fixed.n_cells.item() == 20
    assert combined.publication_report(tmp_path / "report").is_file()
    result.compatibility.clear()
    with pytest.raises(cs.DataError, match="aggregation"):
        cs.ensemble([result, combined])


@pytest.mark.parametrize("value", [0, -1, np.nan, 1.2, np.inf])
def test_invalid_profile_counts_stop_matched_comparisons(value):
    result = type_predictions()
    result.predictions["n_cells"] = result.predictions.n_cells.astype(float)
    result.predictions.loc[0, "n_cells"] = value
    with pytest.raises(cs.DataError, match="n_cells"):
        result.compare("arm", "control", cell_count="n_cells")


def test_pooled_clock_uses_recorded_counts_and_refuses_missing_ones():
    result = type_predictions()
    result.compatibility["aggregation"] = {"by_cell_type": True}
    effects = result.composition("arm", "control", cell_type="type")
    assert effects.loc[effects.analysis.eq("standardized"), "difference"].item() == pytest.approx(
        1.4
    )
    del result.predictions["n_cells"]
    with pytest.raises(cs.DataError, match="n_cells"):
        result.composition("arm", "control", cell_type="type")
