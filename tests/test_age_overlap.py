"""Age support is a property of the sampled groups, independent of predictions."""

import numpy as np
import pandas as pd
import pytest

import clocksmith as cs


def cohort():
    return pd.DataFrame(
        {
            "donor": ["a", "b", "c", "d", "e", "f"],
            "site": ["A", "A", "B", "B", "C", "A"],
            "age": [10, 19, 10, 20, 21, 40],
        }
    )


def overlap(data, **kwargs):
    return cs.age_overlap(data, age="age", sample="donor", by="site", **kwargs)


def test_all_sites_are_required_and_peers_can_cross_a_cut():
    data = cohort()
    report = overlap(data, max_gap=2, cuts=[20, 40])
    assert report.samples.tolist() == [2, 0, 1, 1, 1, 0, 0, 1, 0]
    # A and B agree at 10 but there is no nearby C. At 19 all three are nearby.
    assert report.with_peers.tolist() == [1, 0, 0, 0, 1, 0, 0, 1, 0]
    assert report.fraction.iloc[0] == 0.5
    assert report.min_age.iloc[0] == 10
    assert report.max_age.iloc[0] == 19
    empty = report[report.samples.eq(0)]
    assert empty[["min_age", "max_age", "fraction"]].isna().all().all()
    assert report.age_band.iloc[1] == pd.Interval(20, 40, closed="left")
    assert overlap(data).with_peers.sum() == 0
    assert overlap(data.iloc[:4]).with_peers.tolist() == [1, 1]


def test_replicated_cells_unused_categories_and_input_order():
    data = cohort()
    expected = overlap(data, max_gap=2)
    expanded = data.iloc[[0] * 50 + [1, 2, 3, 4, 5, 5]].iloc[::-1]
    expanded = expanded.assign(
        age=expanded.age.astype("Int64"),
        site=pd.Categorical(expanded.site, categories=["C", "A", "B", "absent"]),
    )
    before = expanded.copy()
    pd.testing.assert_frame_equal(overlap(expanded, max_gap=2), expected, check_dtype=False)
    pd.testing.assert_frame_equal(expanded, before)


def test_gap_is_inclusive_without_rounding_distant_ages_into_range():
    data = pd.DataFrame(
        {
            "donor": ["01", "1", "2"],
            "site": ["a", "b", "b"],
            "age": [20.1, 20.2, np.nextafter(20.2, np.inf)],
        }
    )
    assert overlap(data, max_gap=0.1).with_peers.tolist() == [1, 1]
    data["age"] = ["20.1", "20.2", "20.2"]
    assert overlap(data, max_gap=0.1).with_peers.tolist() == [1, 2]


@pytest.mark.parametrize("dtype", ["float32", "Float32"])
def test_gap_and_ages_use_the_same_precision(dtype):
    data = cohort().iloc[[0, 2]].copy()
    data["age"] = pd.array([20.1, 40.2], dtype=dtype)
    gap = np.float32(20.1)
    assert overlap(data, max_gap=gap).with_peers.sum() == 2
    pd.testing.assert_frame_equal(overlap(data, max_gap=gap), overlap(data, max_gap=float(gap)))


@pytest.mark.parametrize("ages", [[1, True], [True, 1], [0, False], [0, np.bool_(False)]])
def test_boolean_cannot_hide_behind_an_equal_number(ages):
    data = cohort().iloc[[0, 2]].copy()
    data["age"] = np.array(ages, dtype=object)
    with pytest.raises(cs.DataError, match="numeric ages"):
        overlap(data)


@pytest.mark.parametrize("gap", [-1, False, np.bool_(True), "2", np.nan, np.inf, None])
def test_invalid_gap(gap):
    with pytest.raises(cs.DataError, match="max_gap"):
        overlap(cohort(), max_gap=gap)


@pytest.mark.parametrize("age", [False, "old", None, np.inf, np.nan, -np.inf, 1j])
def test_invalid_age(age):
    data = cohort().astype({"age": object})
    data.loc[1, "age"] = age
    with pytest.raises(cs.DataError, match="finite numeric ages"):
        overlap(data)


def test_reject_conflicting_metadata_instead_of_removing_samples():
    data = cohort()
    with pytest.raises(cs.DataError, match="one age"):
        overlap(pd.concat([data, data.assign(age=30)]))
    with pytest.raises(cs.DataError, match="one group"):
        overlap(pd.concat([data, data.assign(site="new")]))
    with pytest.raises(cs.DataError, match="two observed groups"):
        overlap(data.iloc[:2])
    with pytest.raises(cs.DataError, match="group labels"):
        overlap(data.assign(site=["A", "B", "B", "C", None, "A"]))
    with pytest.raises(cs.DataError, match="Ambiguous"):
        overlap(data.assign(donor=[1, "1", "b", "c", "d", "e"]))
    with pytest.raises(cs.DataError, match="Multiple"):
        overlap(data.assign(subject=["a", "a", "b", "c", "d", "e"]))


def test_reject_inappropriate_fields_and_cuts():
    data = cohort()
    with pytest.raises(cs.DataError, match="Missing"):
        overlap(data.drop(columns="site"))
    with pytest.raises(cs.DataError, match="unique"):
        overlap(pd.concat([data, data[["site"]]], axis=1))
    with pytest.raises(cs.DataError, match="separate"):
        cs.age_overlap(data, age="age", sample="donor", by="age")
    with pytest.raises(cs.DataError, match="observed metadata"):
        cs.age_overlap(data.assign(predicted=2), age="predicted", sample="donor", by="site")
    with pytest.raises(cs.DataError, match="increasing"):
        overlap(data, cuts=[30, 20])
