import numpy as np
import pandas as pd
import pytest

from clocksmith.accelerate import acceleration
from clocksmith.errors import DataError

SHIFT = 4.0


def predictions(samples_per_group: int = 4, cells: int = 60, seed: int = 0) -> pd.DataFrame:
    """Predicted ages where 'tau' cells look SHIFT days older than controls."""
    rng = np.random.default_rng(seed)
    rows = []
    for age in (10, 30):
        for genotype, shift in (("control", 0.0), ("tau", SHIFT)):
            for n in range(samples_per_group):
                sample_effect = rng.normal(0, 0.3)
                values = age + shift + sample_effect + rng.normal(0, 1.0, cells)
                rows.extend((age, genotype, f"{genotype}_{age}_{n}", value) for value in values)
    return pd.DataFrame(rows, columns=["age", "genotype", "sample", "expected_age"])


def compare(table: pd.DataFrame, **kwargs) -> pd.DataFrame:
    settings = {"by": "genotype", "reference": "control", "within": ["age"], "sample": "sample"}
    return acceleration(table, **{**settings, **kwargs})


def test_the_planted_shift_is_recovered_within_each_age():
    result = compare(predictions())

    per_age = result[result["age"] != "all"]
    assert list(per_age["age"]) == ["10", "30"]
    assert set(per_age["genotype"]) == {"tau"}
    assert (per_age["difference"] - SHIFT).abs().max() < 0.6
    assert per_age["ci_low"].lt(SHIFT).all()
    assert per_age["ci_high"].gt(SHIFT).all()
    assert (per_age["n_samples"] == 4).all()
    assert (per_age["n_cells"] == 240).all()


def test_the_last_row_pools_the_strata():
    overall = compare(predictions()).iloc[-1]

    assert overall["age"] == "all"
    assert abs(overall["difference"] - SHIFT) < 0.5
    assert overall["ci_low"] < SHIFT < overall["ci_high"]


def test_repeated_animals_do_not_create_an_independent_pooled_estimate(caplog):
    original = predictions()
    table = pd.concat([original.assign(kind="A"), original.assign(kind="B")])
    result = compare(table, within=["kind", "age"])
    assert len(result) == 4
    assert set(result["kind"]) == {"A", "B"}
    assert "multiple strata" in caplog.text


def test_welch_cannot_compare_an_animal_with_itself():
    table = predictions()
    table.loc[0, "genotype"] = "tau"
    with pytest.raises(DataError, match="independent"):
        compare(table)


def test_identical_groups_show_no_shift():
    table = predictions()
    table["expected_age"] -= np.where(table["genotype"] == "tau", SHIFT, 0.0)

    overall = compare(table).iloc[-1]

    assert overall["ci_low"] < 0 < overall["ci_high"]


def test_one_sample_a_side_gives_the_difference_without_an_interval():
    result = compare(predictions(samples_per_group=1))

    assert (result["difference"] - SHIFT).abs().max() < 1.5
    assert result[["ci_low", "ci_high"]].isna().all().all()


def test_intervals_cover_the_truth_about_as_often_as_they_claim():
    covered = []
    for seed in range(200):
        row = compare(predictions(samples_per_group=3, cells=20, seed=seed)).iloc[0]
        covered.append(row["ci_low"] < SHIFT < row["ci_high"])

    assert 0.90 <= np.mean(covered) <= 0.99


def test_two_samples_a_side_gives_a_wide_interval():
    few = compare(predictions(samples_per_group=2)).iloc[0]
    many = compare(predictions(samples_per_group=8)).iloc[0]

    assert few["ci_high"] - few["ci_low"] > 3 * (many["ci_high"] - many["ci_low"])


def test_without_a_sample_column_cells_are_the_unit_and_a_warning_says_so(caplog):
    result = compare(predictions(), sample=None)

    assert (result["n_samples"].isna()).all()
    assert result["ci_low"].notna().all()
    assert "not independent" in caplog.text


def test_a_stratum_without_the_reference_group_is_left_out(caplog):
    table = predictions()
    table = table[~((table["age"] == 30) & (table["genotype"] == "control"))]

    result = compare(table)

    assert list(result["age"]) == ["10", "all"]
    assert "30" in caplog.text


def test_unknown_reference_lists_the_groups():
    with pytest.raises(DataError, match=r"'wild type'.*control.*tau"):
        compare(predictions(), reference="wild type")


def test_missing_columns_are_named():
    with pytest.raises(DataError, match="'batch'"):
        compare(predictions(), within=["age", "batch"])


def test_the_predicted_value_column_is_found_or_must_be_named():
    table = predictions()
    regression = table.rename(columns={"expected_age": "predicted"})
    assert abs(compare(regression).iloc[-1]["difference"] - SHIFT) < 0.5

    table["expected_dose"] = 1.0
    with pytest.raises(DataError, match=r"expected_age.*expected_dose"):
        compare(table)
    assert abs(compare(table, value="expected_age").iloc[-1]["difference"] - SHIFT) < 0.5


@pytest.mark.parametrize("column", ["age", "genotype", "sample", "expected_age"])
def test_missing_values_cannot_turn_into_groups_or_silently_drop_cells(column):
    table = predictions()
    table.loc[0, column] = np.nan
    with pytest.raises(DataError, match=f"Missing '{column}' in 1 row"):
        compare(table)


def test_no_overlapping_strata_gives_an_actionable_error():
    table = predictions()
    table = table[(table["age"] == 10) == (table["genotype"] == "control")]
    with pytest.raises(DataError, match="No group can be compared"):
        compare(table)


def test_the_value_column_must_exist_and_be_finite():
    table = predictions()
    with pytest.raises(DataError, match="reading"):
        compare(table, value="reading")
    table.loc[0, "expected_age"] = np.inf
    with pytest.raises(DataError, match="finite"):
        compare(table)
