"""The simple summaries that can hide poor coverage or biased readings."""

import numpy as np
import pandas as pd
import pytest

import clocksmith as cs


def test_coverage_keeps_opposing_folds_and_ignores_inactive_genes():
    # Averaging signed coefficients first would make the missing gene disappear.
    weights = pd.DataFrame(
        {"first": [9, -1, 0, 0], "second": [-9, 0, 1, 0]}, index=["A", "B", "C", "D"]
    )
    report = cs.coefficient_coverage(weights, ["B", "C", "other"])
    assert report["active_genes"] == 3
    assert report["matched_genes"] == 2
    assert report["coverage"] == pytest.approx(2 / 3)
    assert report["coefficient_coverage"] == pytest.approx(0.1)
    assert report["missing_shares"] == pytest.approx({"A": 0.9})
    assert cs.coefficient_coverage(weights.iloc[::-1, ::-1], ["C", "B"]) == report


def test_coefficient_units_and_exact_identifiers():
    coef = pd.Series([1e308, -1e308, 0], index=["01", "nan", "silent"])
    assert cs.coefficient_coverage(coef, ["1", "nan"])["missing_shares"] == {"01": 0.5}
    assert cs.coefficient_coverage(coef, ["other"])["coefficient_coverage"] == 0
    assert cs.coefficient_coverage(coef, coef.index)["coefficient_coverage"] == 1
    assert cs.coefficient_coverage(coef, coef.index)["missing_shares"] == {}


@pytest.mark.parametrize("genes", [["A", "A"], [" A"], ["A", None], ["A", 2], "ABC"])
def test_reject_bad_panel_identity(genes):
    with pytest.raises(cs.DataError):
        cs.coefficient_coverage(pd.Series([1], index=["A"]), genes)


@pytest.mark.parametrize(
    "weights",
    [
        pd.Series([1, -2], index=["A", "A"]),
        pd.Series([1, np.nan], index=["A", "B"]),
        pd.Series([np.inf], index=["A"]),
        pd.Series([0], index=["A"]),
        pd.Series([True], index=["A"]),
        pd.Series([1j], index=["A"]),
        pd.Series([1, 2], index=["A", "(Intercept)"]),
        pd.Series([1, 2], index=["intercept", "A"]),
        pd.DataFrame([[1, 2]], columns=["fit", "fit"], index=["A"]),
        pd.DataFrame(index=["A"]),
    ],
)
def test_reject_bad_coefficients(weights):
    with pytest.raises(cs.DataError):
        cs.coefficient_coverage(weights, ["A"])


def readings(table, classes=None):
    return cs.import_predictions(
        table, target="age", sample="donor", units="years", provenance="simulation", classes=classes
    )


def example():
    return pd.DataFrame(
        {
            "donor": ["x", "x", "y", "z", "w"],
            "site": ["a", "a", "b", "a", "b"],
            "age": [20, 20, 30, 40, 60],
            "predicted": [10, 50, 50, 30, 40],
        },
        index=list("abcde"),
    )


def test_error_cancellation_and_group_boundaries():
    result = readings(example())
    overall = result.age_errors()
    assert overall.iloc[0].samples == 4
    assert overall.iloc[0].mean_error == 0
    assert overall.iloc[0].mae == 15
    assert overall.iloc[0].mae == result.scores()["unit_mae"]
    bands = result.age_errors(cuts=[40, 60])
    assert bands.samples.tolist() == [2, 1, 1]
    assert bands.mean_age.tolist() == [25, 40, 60]
    assert bands.mean_prediction.tolist() == [40, 30, 40]
    assert bands.mean_error.tolist() == [15, -10, -20]
    assert bands.mae.tolist() == [15, 10, 20]
    assert bands.age_band.iloc[1] == pd.Interval(40, 60, closed="left")
    stratified = result.age_errors(cuts=[40, 60], by="site")
    assert len(stratified) == 4
    assert stratified.samples.sum() == 4
    assert set(stratified.group) == {"a", "b"}
    other = readings(example().iloc[::-1]).age_errors(cuts=[40, 60], by="site")
    pd.testing.assert_frame_equal(stratified, other)


def test_imported_report_shows_cancellation_without_changing_tables(tmp_path):
    clock = readings(example())
    html = clock.publication_report(tmp_path).read_text(encoding="utf8")
    assert "Across 4 samples, 2 estimates were above the recorded age, 2 below and 0 equal" in html
    assert "mean signed error (estimate minus age) was +0 years" in html
    assert "mean absolute error was 15 years" in html
    assert not clock.tables


def test_unlabeled_and_invalid_imports_do_not_report_fabricated_bias(tmp_path):
    clock = readings(example().drop(columns="age"))
    html = clock.publication_report(tmp_path / "unknown").read_text(encoding="utf8")
    assert "signed error" not in html
    clock = readings(example().assign(age=[10, 20, 30, 40, 60]))
    html = clock.publication_report(tmp_path / "conflict").read_text(encoding="utf8")
    assert "signed error" not in html
    assert "Sample errors unavailable" in html


def test_group_membership_alone_can_look_predictive():
    table = pd.DataFrame(
        {
            "donor": ["a", "b", "c", "d"],
            "site": ["west", "west", "east", "east"],
            "age": [4, 6, 14, 16],
            "predicted": [5, 5, 15, 15],
        }
    )
    clock = readings(table)
    assert "mae_saved" not in clock.age_errors()
    pooled = clock.age_errors(compare_shared=True)
    assert pooled.shared_prediction.item() == 10
    assert pooled.shared_mae.item() == 5
    assert pooled.mae_saved.item() == 4
    sites = clock.age_errors(by="site", compare_shared=True).set_index("group")
    assert sites.shared_prediction.to_dict() == {"west": 5, "east": 15}
    assert sites.mae_saved.eq(0).all()


def test_shared_prediction_counts_each_donor_once_before_cutting_by_age():
    table = example().assign(predicted=[10, 30, 32, 40, 60])
    # Site a contains donors with two and one cells, averaging 20 and 40.
    # Site b contains donors averaging 32 and 60.
    clock = readings(table)
    report = clock.age_errors(by="site", cuts=[40], compare_shared=True)
    assert report.shared_prediction.tolist() == [30, 30, 46, 46]
    assert report.shared_mae.tolist() == [10, 10, 16, 14]
    assert report.mae_saved.tolist() == [10, 10, 14, 14]
    other = readings(table.iloc[::-1]).age_errors(by="site", cuts=[40], compare_shared=True)
    pd.testing.assert_frame_equal(report, other)
    one = readings(table.iloc[:2]).age_errors(compare_shared=True)
    assert one.shared_prediction.item() == 20
    assert one.mae_saved.item() == 0


def test_batch_averages_can_beat_both_a_training_age_and_a_site_average():
    data = pd.DataFrame(
        {
            "donor": list("abcdefgh"),
            "site": ["a"] * 4 + ["b"] * 4,
            "batch": [1, 1, 2, 2] * 2,
            "age": [30, 40, 70, 80, 70, 80, 30, 40],
            "predicted": [35, 35, 75, 75, 75, 75, 35, 35],
        }
    )
    result = readings(data)
    assert (data.age - 55).abs().mean() == 20
    for column in ("site", "batch"):
        assert result.age_errors(by=column, compare_shared=True).mae_saved.eq(15).all()

    joint = result.age_errors(by=["site", "batch"], compare_shared=True)
    assert joint.columns[:2].tolist() == ["site", "batch"]
    assert joint.samples.tolist() == [2, 2, 2, 2]
    assert joint.mae.eq(5).all()
    assert joint.shared_prediction.tolist() == [35, 75, 75, 35]
    assert joint.mae_saved.eq(0).all()
    assert result.age_errors(shared_by=["site", "batch"]).mae_saved.item() == 0
    assert result.age_errors(shared_by="site").mae_saved.item() == 15


def test_pooled_age_errors_weight_donors_and_keep_the_full_group_reference():
    data = example().assign(
        site=["a", "a", "a", "a", "b"],
        batch=[1, 1, 1, 1, 1],
        predicted=[10, 30, 30, 40, 60],
    )
    clock = readings(data)
    groups = ["site", "batch"]
    pooled = clock.age_errors(shared_by=groups)
    assert pooled.samples.item() == 4
    assert pooled.singletons.item() == 1
    assert pooled.mae_saved.item() == 5
    assert "shared_prediction" not in pooled
    bands = clock.age_errors(shared_by=groups, cuts=[40, 50])
    assert bands.samples.tolist() == [2, 1, 1]
    assert bands.singletons.tolist() == [0, 0, 1]
    assert bands.shared_mae.tolist() == [5, 10, 0]
    assert bands.mae_saved.tolist() == [5, 10, 0]
    pd.testing.assert_frame_equal(
        bands, readings(data.iloc[::-1]).age_errors(shared_by="site", cuts=[40, 50])
    )


def test_pooled_improvement_can_hide_worse_predictions_for_younger_samples():
    data = pd.DataFrame(
        {
            "donor": list("abcd"),
            "site": ["a", "a", "b", "b"],
            "age": [10, 60, 10, 60],
            "predicted": [0, 30, 0, 30],
        }
    )
    clock = readings(data)
    assert clock.age_errors(shared_by="site").mae_saved.item() == 5
    bands = clock.age_errors(shared_by="site", cuts=[40])
    assert bands.mae_saved.tolist() == [-5, 15]
    assert bands.mean_error.tolist() == [-10, -30]


@pytest.mark.parametrize("field", ["age", "predicted", "donor", "unknown", [], ["site", "site"]])
def test_shared_group_validation(field):
    with pytest.raises(cs.DataError):
        readings(example()).age_errors(shared_by=field)
    with pytest.raises(cs.DataError, match="pooled"):
        readings(example()).age_errors(by="site", shared_by="site")


def test_joint_groups_preserve_donor_weights_and_do_not_join_labels_as_text():
    # The first two (site, batch) pairs would both become "a-b-c".
    data = example().assign(
        site=["a-b", "a-b", "a", "a-b", "a"],
        batch=["c", "c", "b-c", "c", "b-c"],
        predicted=[10, 30, 32, 40, 60],
    )
    data["batch"] = pd.Categorical(data.batch, categories=["b-c", "c", "unused"])
    data["predicted"] = data.predicted.astype(np.float32)
    report = readings(data).age_errors(by=["site", "batch"], cuts=[40], compare_shared=True)
    assert report.samples.tolist() == [1, 1, 1, 1]
    assert report.shared_prediction.tolist() == [46, 46, 30, 30]
    assert report.mae_saved.tolist() == [14, 14, 10, 10]
    other = readings(data.iloc[::-1]).age_errors(
        by=("site", "batch"), cuts=[40], compare_shared=True
    )
    pd.testing.assert_frame_equal(report, other)
    plain = readings(data).age_errors(by=["site", "batch"], cuts=[40])
    pd.testing.assert_frame_equal(report[plain.columns], plain)
    pd.testing.assert_frame_equal(
        readings(data).age_errors(by=["site"]), readings(data).age_errors(by="site")
    )


def test_one_donor_in_a_band_can_still_belong_to_a_larger_batch():
    data = example().assign(batch=[1, 1, 1, 1, 2], predicted=[10, 30, 32, 40, 60])
    report = readings(data).age_errors(by=["site", "batch"], cuts=[40], compare_shared=True)
    assert report.samples.tolist() == [1, 1, 1, 1]
    # The two age bands at site a share a reference. Site b has two singleton batches.
    assert report.shared_prediction.tolist() == [30, 30, 32, 60]
    assert report.mae_saved.tolist() == [10, 10, 0, 0]


@pytest.mark.parametrize("by", [[], ["site", "site"], ["site", " "], ["site", None], 1])
def test_invalid_grouping_columns(by):
    with pytest.raises(cs.DataError, match="grouping column"):
        readings(example()).age_errors(by=by)


def test_all_grouping_columns_require_independent_complete_sample_labels():
    data = example().assign(batch=["x", "y", "z", "z", "y"], mae_saved=0)
    for name in ["age", "predicted", "expected_age", "donor"]:
        with pytest.raises(cs.DataError, match="site"):
            readings(data).age_errors(by=["site", name], compare_shared=True)
    with pytest.raises(cs.DataError, match="one 'batch'"):
        readings(data).age_errors(by=["site", "batch"])
    with pytest.raises(cs.DataError, match="complete"):
        readings(data.assign(batch=None)).age_errors(by=["site", "batch"])
    with pytest.raises(cs.DataError, match="missing"):
        readings(data).age_errors(by=["site", "unknown"])
    with pytest.raises(cs.DataError, match="Rename"):
        readings(data).age_errors(by=["site", "mae_saved"], compare_shared=True)


def test_ordering_and_absolute_error_are_different_questions():
    data = example().iloc[[0, 2]].copy()
    # Correct order, but both predictions are below both actual ages.
    result = readings(data.assign(predicted=[5, 15])).age_errors(compare_shared=True)
    assert result.mae.item() == 15
    assert result.mae_saved.item() == 0
    reversed_order = readings(data.assign(predicted=[30, 20])).age_errors(compare_shared=True)
    assert reversed_order.mae_saved.item() == -5


@pytest.mark.parametrize("column", ["age", "donor", "predicted"])
def test_shared_reference_requires_independent_groups(column):
    with pytest.raises(cs.DataError, match="site"):
        readings(example()).age_errors(by=column, compare_shared=True)


@pytest.mark.parametrize("cuts", [[1, 1], [3, 2], [np.inf], [np.nan], [True], "123", [[1]]])
def test_bad_boundaries(cuts):
    with pytest.raises(cs.DataError, match="cut"):
        readings(example()).age_errors(cuts=cuts)


def test_groups_cannot_split_or_drop_donors():
    data = example()
    with pytest.raises(cs.DataError, match="missing"):
        readings(data).age_errors(by="missing")
    data.loc["a", "site"] = "b"
    with pytest.raises(cs.DataError, match="one"):
        readings(data).age_errors(by="site")
    data.loc["a", "site"] = None
    with pytest.raises(cs.DataError, match="complete"):
        readings(data).age_errors(by="site")


def test_probability_weighted_numeric_age_only():
    data = pd.DataFrame(
        {
            "donor": ["x", "y"],
            "age": ["10", "20"],
            "predicted": ["10", "20"],
            "probability_10": [0.8, 0.1],
            "probability_20": [0.2, 0.9],
        }
    )
    summary = readings(data, ["10", "20"]).age_errors(cuts=[20])
    np.testing.assert_allclose(summary.mean_error, [2, -1])
    shared = readings(data, ["10", "20"]).age_errors(cuts=[20], compare_shared=True)
    np.testing.assert_allclose(shared.shared_prediction, [15.5, 15.5])
    np.testing.assert_allclose(shared.mae_saved, [3.5, 3.5])
    nonnumeric = data.rename(
        columns={"probability_10": "probability_young", "probability_20": "probability_old"}
    ).replace({"10": "young", "20": "old"})
    with pytest.raises(cs.DataError, match="numeric"):
        readings(nonnumeric, ["young", "old"]).age_errors()


def test_bad_folds_are_rejected_before_summarizing():
    result = readings(example())
    result.predictions["fold"] = [0, 1, 2, 3, 4]
    with pytest.raises(cs.DataError, match="fold"):
        result.age_errors()


def test_unequal_fits_use_total_weight_and_missing_shares_sum_to_complement():
    weights = pd.DataFrame({"large": [-8, 0, 1], "small": [0, 1, 0]}, index=["A", "B", "C"])
    report = cs.coefficient_coverage(weights, ["B"])
    assert report["coefficient_coverage"] == pytest.approx(0.1)
    assert report["missing_shares"] == pytest.approx({"A": 0.8, "C": 0.1})
    assert list(report["missing_shares"]) == ["A", "C"]


def test_sample_column_with_a_summary_name():
    data = example().rename(columns={"donor": "group"})
    result = cs.import_predictions(
        data, sample="group", target="age", units="years", provenance="simulation"
    )
    assert result.age_errors(by="site").samples.tolist() == [2, 2]


@pytest.mark.parametrize("age", [np.float32(18.7), 36.030116358658454])
def test_numeric_observation_stays_on_its_own_boundary(age):
    frame = pd.DataFrame({"age": [age], "predicted": [age], "donor": ["a"]})
    result = readings(frame)
    band = result.age_errors(cuts=[age]).iloc[0]
    assert band.age_band.left == age
    assert band.mean_age == age
    assert band.mae == result.scores()["unit_mae"] == 0


def test_error_summary_handles_nullable_dtypes():
    result = readings(example().assign(predicted=[10.5, 49.5, 50.0, 30.0, 40.0]))
    result.predictions = result.predictions.convert_dtypes()
    assert result.age_errors().iloc[0].mae == result.scores()["unit_mae"] == 15


def test_numeric_class_codes_are_not_ages():
    table = pd.DataFrame(
        {
            "age": [0, 1],
            "donor": ["a", "b"],
            "probability_20": [0.8, 0.2],
            "probability_30": [0.2, 0.8],
        }
    )
    result = readings(table, ["20", "30"])
    for method in (result.scores, result.age_errors):
        with pytest.raises(cs.DataError, match="outside the trained label set"):
            method()


@pytest.mark.parametrize("value", [pd.NaT, pd.Timestamp("2000-01-01"), True, 20 + 1j])
def test_non_age_predictions_are_rejected_before_conversion(value):
    with pytest.raises(cs.DataError):
        readings(pd.DataFrame({"age": [20], "predicted": [value], "donor": ["a"]}))


def test_coefficient_coverage_preserves_exact_threshold():
    weights = pd.Series([9, 1], index=["A", "B"])
    assert cs.coefficient_coverage(weights, ["A"])["coefficient_coverage"] == 0.9
