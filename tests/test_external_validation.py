"""A frozen clock must score the requested expression and biological units."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import clocksmith as cs
from clocksmith.cli import main


@pytest.fixture(scope="module")
def clocks(tmp_path_factory):
    cells = cs.datasets.synthetic()
    cells.obs["type"] = ["A", "B"] * (cells.n_obs // 2)
    study = cs.prepare(cells, cell_type="type", units="months")
    root = tmp_path_factory.mktemp("transfer")
    return {
        name: source.benchmark(
            models=["ridge"], task="regression", device="cpu", folds=3, output=root / name
        ).best()
        for name, source in [
            ("cells", study),
            ("bulk", study.bulk(min_cells=10)),
            ("types", study.bulk(by_cell_type=True, min_cells=10)),
        ]
    }


@pytest.fixture
def query():
    cells = cs.datasets.synthetic(seed=42)
    cells.obs["animal"] = "external-" + cells.obs.animal
    cells.obs["type"] = ["A", "B"] * (cells.n_obs // 2)
    return cells


@pytest.mark.parametrize("kind", ["cells", "bulk", "types"])
def test_validation_cannot_count_two_libraries_as_two_animals(clocks, query, kind):
    query.obs["library"] = query.obs.animal.astype(str)
    query.obs.loc[query.obs_names[:12], "library"] = "second"
    if kind == "types":
        # Both profiles for this type clear the ten-cell pooling minimum.
        query.obs.loc[query.obs_names[:24], "type"] = "A"
    with pytest.raises(cs.DataError, match="animal"):
        clocks[kind].validate(query, sample="library")


@pytest.mark.parametrize("kind", ["cells", "bulk", "types"])
def test_alternate_sample_column_cannot_hide_training_animals(clocks, query, kind):
    clock = clocks[kind]
    query.obs["library"] = "lib-" + query.obs.animal
    assert clock.validate(query, sample="library").compatibility["overlap"] == []
    query.obs["animal"] = query.obs.animal.str.removeprefix("external-")
    assert set(clock.check_compatibility(query, sample="library")["overlap"]) == set(
        query.obs.animal
    )
    with pytest.raises(cs.DataError, match="overlap"):
        clock.validate(query, sample="library")


def test_external_comparison_checks_cell_types_behind_positional_row_ids(clocks, query):
    a, b = (clocks["types"].validate(query[query.obs.type == t].copy()) for t in "AB")
    assert a.predictions.index.equals(b.predictions.index)
    paired = cs.ensemble([a, a])
    cs.compare_clocks({"a": a, "same": paired}, reference="a", repeats=10)
    for left in [a, paired]:
        with pytest.raises(cs.DataError, match="type"):
            cs.compare_clocks({"a": left, "b": b}, reference="a", repeats=10)
    b.predictions["type"] = "A"
    b.predictions["n_cells"] += 1
    with pytest.raises(cs.DataError, match="n_cells"):
        cs.compare_clocks({"a": a, "b": b}, reference="a", repeats=10)


@pytest.mark.parametrize("kind", ["cells", "bulk"])
def test_custom_training_key_is_a_subject_even_when_libraries_are_named(clocks, query, kind):
    fit = clocks[kind]
    clock = replace(fit, card={**fit.card, "sample": "participant"})
    query.obs = query.obs.rename(columns={"animal": "participant"})
    query.obs["library"] = [f"lib-{i // 12}" for i in range(query.n_obs)]
    with pytest.raises(cs.DataError, match="participant"):
        clock.validate(query, sample="library")
    if kind == "cells":
        result = clock.validate(query)
        with pytest.raises(cs.DataError, match="participant"):
            result.scores(sample="library")
    else:
        # Each participant still has one group above the ten-cell threshold.
        query.obs["library"] = "L-" + query.obs.participant
        query.obs.loc[query.obs_names[:2], "library"] = "discarded"
        assert clock.validate(query, sample="library").compatibility["samples"] == 18


def test_equal_size_pools_need_the_same_cells_in_each_animal(clocks, query):
    clock = clocks["bulk"]
    a, b = (clock.validate(query[i::2].copy()) for i in (0, 1))
    assert a.predictions.n_cells.equals(b.predictions.n_cells)
    with pytest.raises(cs.DataError, match="original cells"):
        cs.compare_clocks({"a": a, "b": b}, reference="a")
    with pytest.raises(cs.DataError, match="original cells"):
        cs.ensemble([a, b])
    # Reordering cells within each pool preserves membership.
    order = np.arange(0, query.n_obs, 2).reshape(-1, 12)[:, ::-1].ravel()
    same = clock.validate(query[order].copy())
    cs.compare_clocks({"a": a, "same": cs.ensemble([a, same])}, reference="a", repeats=10)


def test_excluded_library_cannot_disqualify_a_retained_animal(clocks, query):
    query.obs["library"] = query.obs.animal.astype(str)
    query.obs.loc[query.obs_names[:2], "library"] = "excluded"
    result = clocks["bulk"].validate(query, sample="library")
    assert result.compatibility["samples"] == query.obs.animal.nunique()


@pytest.mark.parametrize("source", ["raw", "layer", "h5ad"])
def test_transfer_requires_a_matrix_choice(clocks, query, source, tmp_path):
    clock = clocks["bulk"]
    original = clock.predict(query)
    if source == "raw":
        query.raw = query.copy()
    else:
        query.layers["counts"] = query.X.copy()
    query.X = query.X[:, ::-1].copy()
    if source == "h5ad":
        query.write_h5ad(tmp_path / "query.h5ad")
        query = tmp_path / "query.h5ad"
    for method in (clock.check_compatibility, clock.validate):
        with pytest.raises(cs.DataError, match="layer="):
            method(query)
    layer = "raw" if source == "raw" else "counts"
    result = clock.validate(query, layer=layer)
    assert result.compatibility["layer"] == layer
    np.testing.assert_array_equal(result.predictions.predicted, original.predicted)
    assert not np.allclose(clock.predict(query, layer="X").predicted, original.predicted)


@pytest.mark.parametrize("kind", ["bulk", "types"])
def test_pooled_rows_must_match_the_clock(clocks, query, kind):
    clock = clocks[kind]
    with pytest.raises(cs.DataError, match="one row"):
        clock.validate(query, aggregated=True)
    by = ["type"] if kind == "types" else []
    pooled = cs.pseudobulk(query, sample="animal", by=by, keep=["age"])
    expected = clock.predict(query)
    actual = clock.validate(pooled, aggregated=True)
    pd.testing.assert_frame_equal(actual.predictions, expected)
    assert actual.compatibility["aggregation"]["preaggregated"] is True
    assert actual.compatibility["aggregation"]["input_samples"] is None
    if kind == "types":
        del pooled.obs["type"]
        with pytest.raises(cs.DataError, match="type"):
            clock.apply(pooled, aggregated=True)


@pytest.mark.parametrize("count", [None, 9, 10.5, np.inf, np.nan, "unknown"])
def test_preaggregated_profiles_must_meet_the_saved_minimum(clocks, query, count):
    pooled = cs.pseudobulk(query, sample="animal", keep=["age"])
    if count is None:
        del pooled.obs["n_cells"]
    else:
        pooled.obs["n_cells"] = [count] + [24] * 17
    with pytest.raises(cs.DataError, match="n_cells"):
        clocks["bulk"].check_compatibility(pooled, aggregated=True)


def test_retention_counts_whole_samples_and_lost_cell_types(clocks, query, tmp_path):
    # Remove 21 cells from one animal and four type-A cells from the next.
    keep = np.ones(len(query), dtype=bool)
    keep[:21] = False
    keep[24:32:2] = False
    q = query[keep].copy()
    clock = clocks["types"]
    result = clock.validate(q)
    check = result.compatibility
    assert check == {**clock.check_compatibility(q), "missing_policy": "error"}
    counts = check["aggregation"]
    assert counts["input_samples"] == 18
    assert check["samples"] == 17
    assert counts["input_profiles"] == 36
    assert check["rows"] == 33
    assert counts["input_cells"] == 407
    assert counts["excluded_cells"] == 11
    assert counts["min_cells"] == 10
    assert any("excluded" in w.lower() for w in check["warnings"])
    report = result.publication_report(tmp_path)
    assert "Across 17 samples," in report.read_text("utf8")
    for path in [report, tmp_path / "methods.md"]:
        text = path.read_text("utf8")
        assert "17 of 18 samples" in text
        assert "33 of 36" in text
    assert json.loads((tmp_path / "compatibility.json").read_text()) == check


def test_minimum_cannot_hide_an_overlapping_donor(clocks, query):
    query.obs.loc[query.obs.index[:24], "animal"] = "animal-00"
    with pytest.raises(cs.DataError, match="overlap"):
        clocks["bulk"].validate(query[21:].copy())


def test_explicit_sample_typo_and_wrong_aggregation_are_errors(clocks, query):
    with pytest.raises(cs.DataError, match="typo"):
        clocks["cells"].apply(query, sample="typo")
    with pytest.raises(cs.DataError, match="aggregated"):
        clocks["cells"].apply(query, aggregated=True)


def test_count_field_cannot_replace_a_group_identifier(query):
    query.obs["n_cells"] = query.obs.animal
    with pytest.raises(cs.DataError, match="n_cells"):
        cs.pseudobulk(query, sample="n_cells")


def test_single_clock_score_rejects_donors_in_multiple_folds():
    data = pd.DataFrame(
        {"id": ["01", "01", "1"], "age": [9, 9, 12], "predicted": [9, 9, 12], "fold": [1, 2, 2]}
    )
    r = cs.import_predictions(data, target="age", sample="id", units="days", provenance="CV")
    with pytest.raises(cs.DataError, match="fold"):
        r.scores()


@pytest.mark.parametrize("fault", ["missing", "infinite", "duplicate", "no_readings", "empty"])
def test_scores_never_silently_drop_the_worst_sample(fault):
    table = pd.DataFrame({"id": list("abc"), "age": 3, "predicted": [3, 3, 33]})
    r = cs.import_predictions(table, target="age", sample="id", units="months", provenance="test")
    assert r.scores()["unit_mae"] == 10
    if fault == "duplicate":
        r.predictions = pd.concat([r.predictions, r.predictions.iloc[:1]])
    elif fault == "no_readings":
        del r.predictions["predicted"]
    elif fault == "empty":
        r.predictions = r.predictions.iloc[:0]
    else:
        r.predictions.loc[2, "predicted"] = np.nan if fault == "missing" else np.inf
    with pytest.raises(cs.DataError):
        r.scores()


@pytest.mark.parametrize(
    ("column", "value"),
    [("predicted", "3"), ("expected_age", 3), ("probability_3", 1)],
)
def test_calls_estimates_and_probabilities_must_agree(column, value):
    data = pd.DataFrame(
        {"id": list("abc"), "age": 3, "probability_3": [1, 1, 0], "probability_30": [0, 0, 1]}
    )
    r = cs.import_predictions(
        data, target="age", sample="id", units="months", provenance="test", classes=[3, 30]
    )
    assert r.scores()["mae"] == 9
    r.predictions.loc[2, column] = value
    with pytest.raises(cs.DataError, match="probabilit"):
        r.scores()


@pytest.mark.parametrize("edit", ["measurements", "performance", "samples"])
def test_a_report_cannot_pair_new_readings_with_old_results(clocks, query, tmp_path, edit):
    result = clocks["bulk"].validate(query)
    if edit == "measurements":
        result.predictions["predicted"] += 200
    else:
        result.tables[edit]["mae"] = 0
    with pytest.raises(cs.DataError, match="validate"):
        result.publication_report(tmp_path)
    assert not list(tmp_path.iterdir())


def test_prepare_rejects_a_layer_named_like_the_main_matrix(query):
    query.layers["X"] = query.X[:, ::-1].copy()
    with pytest.raises(cs.DataError, match="Rename"):
        cs.prepare(query, layer="X")


def test_raw_layer_must_be_unambiguous(clocks, query):
    query.raw = query.copy()
    query.layers["raw"] = query.X[:, ::-1].copy()
    with pytest.raises(cs.DataError, match=r"Both \.raw"):
        clocks["cells"].apply(query, layer="raw")


def test_cli_checks_and_scores_the_same_pooled_samples(clocks, query, tmp_path, capsys):
    root = clocks["bulk"].runs[0].parents[2]
    cells = tmp_path / "query.h5ad"
    out = tmp_path / "external"
    args = ["transfer", str(root), str(cells), "--output", str(out), "--layer", "X"]
    query[21:].copy().write_h5ad(cells)
    capsys.readouterr()
    assert main([*args, "--check"]) == 0
    check = json.loads(capsys.readouterr().out)
    assert check["samples"] == 17
    assert check["aggregation"]["input_samples"] == 18
    assert not out.exists()
    assert main([*args, "--aggregated", "--validate"]) == 1
    assert "one row" in capsys.readouterr().err
    assert not out.exists()
    assert main([*args, "--validate"]) == 0
    log = capsys.readouterr()
    assert "17 of 18 samples" in log.out
    assert "unit_mae" in log.out
    assert "excluded" in log.err
    assert (out / "index.html").is_file()


def test_transfer_report_cannot_overwrite_a_trained_study(clocks, query, tmp_path):
    output = tmp_path / "study"
    output.mkdir()
    (output / "study.sha256").write_text("earlier study")
    (output / "predictions.csv").write_text("keep these")
    with pytest.raises(cs.DataError, match="folder"):
        clocks["bulk"].validate(query).publication_report(output)
    assert (output / "predictions.csv").read_text() == "keep these"
    assert not (output / "index.html").exists()


def test_report_refresh_keeps_other_files_private_and_previous_results_intact(
    clocks, query, tmp_path
):
    (tmp_path / "other.csv").write_text("unrelated")
    clock = clocks["bulk"]
    validated = clock.validate(query)
    path = validated.publication_report(tmp_path)
    assert "other.csv" not in path.read_text("utf8")
    assert validated.publication_report(tmp_path) == path
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    for different in [clock.apply(query), clock.validate(query[24:].copy())]:
        with pytest.raises(cs.DataError, match="folder"):
            different.publication_report(tmp_path)
        assert original == {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    with pytest.raises(cs.DataError, match="folder"):
        cs.plan(cs.prepare(query), models=["ridge"], output=tmp_path).initialize()
    assert not (tmp_path / "study.sha256").exists()
