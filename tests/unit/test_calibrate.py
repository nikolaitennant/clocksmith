"""Putting a clock's readings back on the scale of real days."""

import numpy as np
import pandas as pd
import pytest

from clocksmith.accelerate import Calibration, acceleration, calibrate
from clocksmith.errors import DataError

# A synthetic clock with a known linear response.
SCALE, OFFSET = 0.5, 3.0


def experiment(disease_shift: float = 0.0, cells: int = 20) -> pd.DataFrame:
    """Controls at three ages and a disease group that really is older."""
    rows = []
    for age in (5, 25, 45):
        for condition, shift in (("control", 0.0), ("disease", disease_shift)):
            for library in (1, 2, 3):
                reading = OFFSET + SCALE * (age + shift)
                rows += [
                    {
                        "age": age,
                        "condition": condition,
                        "library": f"{condition}_{age}_{library}",
                        "predicted": reading + 0.01 * cell,
                    }
                    for cell in range(cells)
                ]
    return pd.DataFrame(rows)


def test_calibration_measures_what_the_clock_reads_at_each_known_age():
    table = experiment()

    fit = calibrate(table, table["condition"] == "control", sample="library")

    assert fit.ages == (5.0, 25.0, 45.0)
    assert np.allclose(fit.apply(np.array(fit.readings)), [5, 25, 45])
    assert fit.slope == pytest.approx(SCALE, abs=0.01)
    assert fit.n_points == 9


def test_a_real_shift_is_reported_in_real_days_not_the_clock_s_own():
    table = experiment(disease_shift=8.0)
    fit = calibrate(table, table["condition"] == "control", sample="library")

    raw = acceleration(table, by="condition", reference="control", within=["age"], sample="library")
    days = acceleration(
        table,
        by="condition",
        reference="control",
        within=["age"],
        sample="library",
        calibration=fit,
    )

    # On the clock's own scale an 8-day shift reads as 8 * SCALE days.
    inside = raw[raw["age"].isin(["5", "25"])]["difference"]
    assert np.allclose(inside, 8 * SCALE, atol=0.05)
    # In days, where the reference ages reach: 5 + 8 and 25 + 8 are inside, 45 + 8 is not.
    converted = days.set_index("age")["difference"]
    assert converted["5"] == pytest.approx(8.0, abs=0.3)
    assert converted["25"] == pytest.approx(8.0, abs=0.3)
    assert "45" not in converted.index


def test_a_reading_past_the_oldest_reference_is_dropped_not_guessed_at(caplog):
    table = experiment(disease_shift=8.0)
    fit = calibrate(table, table["condition"] == "control", sample="library")

    with caplog.at_level("WARNING", logger="clocksmith.accelerate"):
        days = acceleration(
            table,
            by="condition",
            reference="control",
            within=["age"],
            sample="library",
            calibration=fit,
        )

    assert "outside the reference group's range" in caplog.text
    assert "45" not in set(days["age"])


def test_a_bent_response_is_followed_rather_than_straightened():
    """A clock that answers unevenly across the range still converts correctly."""
    rows = []
    bent = {5: 13.3, 25: 17.9, 45: 27.3, 65: 45.0}
    for age, reading in bent.items():
        rows += [
            {
                "age": age,
                "condition": "control",
                "library": f"{age}_{library}",
                "predicted": reading,
            }
            for library in (1, 2, 3)
        ]
    table = pd.DataFrame(rows)

    fit = calibrate(table, table["condition"] == "control", sample="library")

    assert fit.ages == (5, 25, 45, 65)
    assert np.allclose(fit.apply(np.array(fit.readings)), [5, 25, 45, 65])
    # A reading halfway between two reference ages is halfway between them in days.
    assert fit.apply(np.array([(17.9 + 27.3) / 2]))[0] == pytest.approx(35.0)


def test_libraries_are_the_unit_so_a_large_one_cannot_dominate():
    table = experiment()
    swollen = pd.concat([table, table[table["library"] == "control_5_1"]] * 1)
    many = pd.concat([swollen] + [table[table["library"] == "control_5_1"]] * 40)

    fit = calibrate(many, many["condition"] == "control", sample="library")
    plain = calibrate(table, table["condition"] == "control", sample="library")

    assert fit.slope == pytest.approx(plain.slope, abs=0.01)


def test_a_clock_that_does_not_order_the_reference_ages_is_refused():
    rows = []
    for age, reading in {5: 20.0, 25: 12.0, 45: 30.0}.items():
        rows += [
            {"age": age, "condition": "control", "library": f"{age}_{n}", "predicted": reading}
            for n in (1, 2)
        ]
    table = pd.DataFrame(rows)

    with pytest.raises(DataError, match="do not read older with age"):
        calibrate(table, table["condition"] == "control", sample="library")


def test_one_age_cannot_fix_a_scale():
    table = experiment()
    single = table[table["age"] == 25]

    with pytest.raises(DataError, match="at least two"):
        calibrate(single, single["condition"] == "control", sample="library")


def test_an_empty_reference_says_so():
    table = experiment()

    with pytest.raises(DataError, match="no cells"):
        calibrate(table, table["condition"] == "nothing", sample="library")


def test_both_ends_of_the_curve_are_carried_on_alike():
    """A reading below the youngest reference is as convertible as one above the oldest."""
    # Synthetic measurements with different slopes on each side of the middle age.
    fit = Calibration(
        ages=(5.0, 25.0, 45.0),
        readings=(6.0, 16.0, 31.0),
        range=(4.0, 35.0),
        slope=0.625,
        r=0.98,
        n_points=12,
    )
    below = fit.apply(np.array([4.0, 4.5, 5.0]))
    above = fit.apply(np.array([32.0, 35.0]))
    assert np.allclose(below, [1, 2, 3])
    assert np.allclose(above, [45 + 20 / 15, 45 + 80 / 15])
    assert np.isnan(fit.apply(np.array([3.9, 35.1]))).all()


def test_a_group_name_containing_a_bar_does_not_break_the_comparison():
    """Strata were once joined with '|', so a value holding one split them wrongly."""
    rows = [
        {
            "condition": condition,
            "tissue": "gut|hindgut",
            "library": f"{condition}{n}",
            "predicted": value,
        }
        for condition, values in (("control", [1.0, 1.1, 0.9]), ("mutant", [2.0, 2.1, 1.9]))
        for n, value in enumerate(values)
    ]

    table = acceleration(
        pd.DataFrame(rows),
        by="condition",
        reference="control",
        within=["tissue"],
        sample="library",
    )

    # The stratum itself, then the row pooling the strata.
    assert list(table["tissue"]) == ["gut|hindgut", "all"]
    assert table["difference"].tolist() == pytest.approx([1.0, 1.0])


def test_a_flat_segment_has_no_unique_inverse():
    table = experiment()
    table.loc[table["age"] <= 25, "predicted"] = 8.0
    with pytest.raises(DataError, match="do not read older"):
        calibrate(table, table["condition"] == "control", sample="library")


def test_only_reference_samples_need_complete_ids_and_each_has_one_age():
    table = experiment()
    controls = table["condition"] == "control"
    table.loc[~controls, "library"] = None
    assert calibrate(table, controls, sample="library").n_points == 9
    table.loc[0, "library"] = None
    with pytest.raises(DataError, match="library"):
        calibrate(table, controls, sample="library")
    table.loc[0, "library"] = "control_25_1"
    with pytest.raises(DataError, match="multiple ages"):
        calibrate(table, controls, sample="library")


def test_a_misaligned_reference_mask_is_refused():
    table = experiment()
    mask = table["condition"] == "control"
    with pytest.raises(DataError, match="same row index"):
        calibrate(table, mask.iloc[::-1], sample="library")
