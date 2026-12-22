"""Regression tests for group coverage and control age ordering."""

import numpy as np
import pandas as pd
import pytest

import clocksmith as cs


def controls():
    t = pd.DataFrame(
        {
            "age": [1, 3, 1, 3, 5, 5, 5],
            "date": ["first", "first", "second", "second", "last", "last", "last"],
            "sample_id": list("abcdeef"),
            "sex": ["a", "a", "b", "b", "a", "a", "b"],
            "predicted": [2.0, 6.0, 2.0, 6.0, 9.0, 11.0, 10.0],
        }
    )
    return cs.import_predictions(
        t, target="age", sample="sample_id", units="days", provenance="test"
    )


def test_wholly_unsupported_date_stays_in_report(tmp_path):
    result = controls()
    review = result.calibration(np.ones(7, dtype=bool), group="date", by="sex")
    assert len(review) == 6
    assert review.iloc[-1].linear == pytest.approx(5)
    summary = result.tables["calibration_summary"].set_index("method")
    assert summary.loc["bounded", "coverage"] == pytest.approx(4 / 6)
    assert summary.loc["bounded", "missing_groups"] == 1
    assert summary.loc["native", "matched_group_mae"] == 2
    assert summary.loc["linear", "group_mae"] == pytest.approx(0)
    assert summary.loc["native", "group_mae"] == 3
    assert summary.matched.eq(4).all()
    assert result.tables["control_order"].order.eq("increasing").all()
    html = result.publication_report(tmp_path).read_text(encoding="utf8")
    assert "no supported controls in last" in html
    g = pd.read_csv(tmp_path / "calibration_groups.csv")
    assert g.loc[(g.method == "bounded") & (g.held_group == "last"), "retained"].item() == 0
    assert "matched_group_mae" in html


def test_unknown_query_age_does_not_exclude_measured_controls():
    result = controls()
    controls_only = result.predictions.sample_id.ne("f")
    result.predictions.loc[~controls_only, "age"] = np.nan
    review = result.calibration(controls_only, group="date", by="sex")
    assert set(review["sample"]) == set("abcde")


def test_inverted_age_order_and_no_common_support(tmp_path):
    result = controls()
    result.predictions["predicted"] *= -1
    result.calibration(np.ones(7, dtype=bool), group="date", by="sex")
    assert result.tables["calibration_summary"].matched.eq(0).all()
    assert result.tables["calibration_summary"].matched_group_mae.isna().all()
    assert "Age ordering failed" in result.publication_report(tmp_path).read_text(encoding="utf8")
    result.predictions.loc[4, "sex"] = "b"
    with pytest.raises(cs.DataError, match="per control"):
        result.calibration(np.ones(7, dtype=bool), group="date", by="sex")


def test_split_conformal_counts_samples_and_never_uses_query_labels():
    table = pd.DataFrame(
        {"id": list("aabcdefghij"), "age": [1] * 10 + [100], "predicted": [1, *range(1, 10), 20]}
    )
    result = cs.import_predictions(
        table, target="age", sample="id", units="days", provenance="fixed"
    )
    mask = table.id.ne("j")
    out = result.prediction_intervals(mask)
    assert out.n_calibration.item() == 9
    assert out.lower.item() == 12
    assert out.upper.item() == 28
    result.predictions.loc[~mask, "age"] = np.nan
    pd.testing.assert_frame_equal(result.prediction_intervals(mask), out)
    with pytest.raises(cs.DataError, match="finite interval"):
        result.prediction_intervals(mask, coverage=0.95)
    with pytest.raises(cs.DataError, match="index"):
        result.prediction_intervals(mask.iloc[::-1])
    mask.iloc[0] = False
    with pytest.raises(cs.DataError, match="cannot cross"):
        result.prediction_intervals(mask)


def test_intervals_require_an_independent_fixed_model():
    result = controls()
    mask = result.predictions.sample_id.ne("f")
    result.compatibility["overlap"] = ["a"]
    with pytest.raises(cs.DataError, match="training samples"):
        result.prediction_intervals(mask, coverage=0.8)
    result.compatibility.clear()
    result.predictions["clocksmith_fold"] = [1, 1, 1, 1, 2, 2, 2]
    with pytest.raises(cs.DataError, match="multiple folds"):
        result.prediction_intervals(mask, coverage=0.8)
