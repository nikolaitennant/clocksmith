"""Prediction imports, sample identity and pooling must agree on the unit of analysis."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import clocksmith as cs


@pytest.fixture
def readings():
    return pd.DataFrame(
        {
            "animal": list("abcd"),
            "arm": ["control", "control", "treated", "treated"],
            "age": 20,
            "predicted": [10, 11, 19, 20],
        },
        index=list("wxyz"),
    )


def imported(table, *, target="age", sample="animal", **options):
    return cs.import_predictions(
        table, target=target, sample=sample, units="days", provenance="fixture", **options
    )


def test_repeated_readings_are_not_independent_samples(readings):
    readings["donor_id"] = ["d1", "d1", "d1", "d2"]
    readings["predicted"] = [10, 20, 30, 24]
    result = imported(readings, sample="donor_id")
    assert result.scores()["mae"] == 6
    assert result.scores()["unit_mae"] == 2
    with pytest.raises(cs.DataError, match="donor_id"):
        result.scores(sample="animal")


def test_relabelling_cannot_put_the_same_person_on_both_sides_of_a_contrast(readings):
    result = imported(readings.assign(library=readings.index), sample="library")
    result.predictions["animal"] = ["a", "b", "a", "c"]
    with pytest.raises(cs.DataError, match="animal"):
        result.compare("arm", "control")
    with pytest.raises(cs.DataError, match="animal"):
        cs.compare_clocks({"a": result, "b": result}, reference="a")


def test_calibration_cannot_leak_across_a_donors_libraries(readings):
    table = readings.assign(library=readings.index, animal=["a", "b", "c", "a"])
    result = imported(table, sample="library")
    with pytest.raises(cs.DataError, match="animal"):
        result.prediction_intervals(np.array([True, True, True, False]), coverage=0.5)


@pytest.mark.parametrize("conflict", ["swapped", "missing", "partial"])
def test_ensemble_cannot_inherit_the_first_treatment_assignment(readings, conflict):
    other = readings.copy()
    if conflict == "swapped":
        other["arm"] = readings.arm.iloc[::-1].to_numpy()
    elif conflict == "missing":
        other = other.drop(columns="arm")
    else:
        other.loc["w", "arm"] = None
    a, b = imported(readings), imported(other)
    for models in ([a, b], [b, a], [a, a, b]):
        with pytest.raises(cs.DataError, match="arm"):
            cs.ensemble(models)


def test_ensemble_checks_annotations_by_id_and_preserves_the_contrast(readings):
    other = readings.assign(predicted=readings.predicted + 2).iloc[::-1, ::-1]
    a, b = imported(readings), imported(other)
    for models in ([a, b], [b, a]):
        pooled = cs.ensemble(models)
        assert pooled.compare("arm", "control").difference.item() == 9


@pytest.mark.parametrize("field", ["fold", "clocksmith_fold"])
@pytest.mark.parametrize("labels", [["a", "b", "c", "c"], ["", "", "b", "c"], [1, 1, None, 2]])
def test_agreeing_fold_labels_must_still_describe_whole_samples(readings, field, labels):
    readings["animal"] = ["a", "a", "b", "c"]
    readings[field] = labels
    a = imported(readings)
    with pytest.raises(cs.DataError, match=field):
        cs.ensemble([a, a])


def test_ensemble_ties_do_not_depend_on_which_clock_went_first(readings):
    readings["probability_10"] = readings["probability_2"] = 0.5
    a, b = (imported(readings, classes=order) for order in ([10, 2], [2, 10]))
    assert a.predictions.predicted.eq("10").all()
    for models in ([a, b], [b, a]):
        pooled = cs.ensemble(models).predictions
        assert pooled.predicted.eq("2").all()
        assert list(pooled.filter(like="probability_")) == ["probability_2", "probability_10"]


@pytest.mark.parametrize("training", [[1], ["1"]])
def test_numeric_import_cannot_hide_integer_training_ids(readings, training):
    readings["animal"] = [1.0, 2.0, 3.0, 4.0]
    with pytest.raises(cs.DataError, match="overlap"):
        imported(readings, training_samples=training)


def test_regression_contrasts_use_the_same_estimates_as_scores(readings):
    readings["expected_age"] = [90, 90, 10, 10]
    result = imported(readings)
    assert result.scores()["unit_mae"] == 5
    assert result.compare("arm", "control").difference.item() == 9
    assert "expected_age" not in result.predictions
    assert "expected_age" in readings


def test_a_nominal_classifier_cannot_inherit_a_numeric_reading(readings):
    table = readings.assign(age=["A", "A", "B", "B"], probability_A=[1, 1, 0, 0], expected_age=10)
    table["probability_B"] = 1 - table.probability_A
    result = imported(table, classes=["A", "B"])
    assert result.scores()["accuracy"] == 1
    with pytest.raises(cs.DataError, match="numeric"):
        result.compare("arm", "control")


@pytest.mark.parametrize(
    ("target", "sample"),
    [
        ("predicted", "animal"),
        ("disagreement", "animal"),
        ("age", "age"),
        ("age", "predicted"),
        ("age", "expected_age"),
        ("age", "probability_20"),
    ],
)
def test_prediction_fields_cannot_define_truth_or_samples(readings, target, sample):
    with pytest.raises(cs.DataError):
        imported(readings.assign(expected_age=15, disagreement=1), target=target, sample=sample)


def test_scoring_cannot_regroup_on_the_predictions(readings):
    with pytest.raises(cs.DataError):
        imported(readings).scores(sample="predicted")


@pytest.mark.parametrize("ids", [[1, "1", "c", "d"], [" a", "b", "c", "d"]])
def test_ambiguous_samples_fail_before_grouping(readings, ids):
    readings["animal"] = ids
    with pytest.raises(cs.DataError, match="sample IDs"):
        imported(readings)
    cells = ad.AnnData(np.ones((4, 2)), obs=readings[["animal", "age"]])
    with pytest.raises(cs.DataError, match="sample IDs"):
        cs.pseudobulk(cells, sample="animal")
    with pytest.raises(cs.DataError, match="sample IDs"):
        cs.prepare(cells, age="age", sample="animal", preprocessing="raw")


def test_leading_zeroes_are_significant(readings):
    assert imported(readings.assign(animal=["1", "01", "001", "d"])).scores()["unit_mae"] == 5


@pytest.mark.parametrize("bad", ["a ", "", None])
def test_ambiguous_training_ids_cannot_hide_overlap(readings, bad):
    with pytest.raises(cs.DataError):
        imported(readings, training_samples=[bad])


def test_overlap_survives_pooling_and_prevents_a_paired_comparison(readings):
    clean, other = imported(readings), imported(readings)
    other.compatibility["overlap"] = ["a"]
    pooled = cs.ensemble([clean, cs.ensemble([other, clean])])
    assert pooled.compatibility["overlap"] == ["a"]
    with pytest.raises(cs.DataError, match="training"):
        cs.compare_clocks({"one": clean, "two": pooled}, reference="one")
    with pytest.raises(cs.DataError, match="training"):
        pooled.prediction_intervals(np.array([True, True, True, False]), coverage=0.5)


def test_no_pairing_by_row_position(readings):
    result = imported(readings.reset_index(drop=True))
    assert result.scores()["mae"] == 5
    with pytest.raises(cs.DataError, match="observation IDs"):
        cs.ensemble([result, result])


def test_missing_observation_name(readings):
    with pytest.raises(cs.DataError):
        imported(readings.rename(index={"x": " "}))


@pytest.mark.parametrize("age", [np.inf, -np.inf, "invalid"])
def test_regression_error_requires_finite_observed_ages(readings, age):
    with pytest.raises(cs.DataError):
        imported(readings.assign(age=age)).scores()


def test_scaling_ensemble_weights_does_not_change_the_result(readings):
    a = imported(readings)
    b = imported(readings.assign(predicted=readings.predicted + 2).iloc[::-1])
    mean = cs.ensemble([a, b], weights=[1e308, 1e308])
    np.testing.assert_allclose(mean.predictions.predicted, readings.predicted + 1)
