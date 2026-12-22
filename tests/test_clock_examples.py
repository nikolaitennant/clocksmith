"""Protect the cohort definitions and the paper notebook's safe preview."""

import itertools
import json
from pathlib import Path

import pandas as pd
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_matched_library_folds_and_failure_on_missing_replicate(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    import timeflies_libraries as libraries

    table = pd.DataFrame(
        [
            (age, sex, f"{age}-{sex}-{i}")
            for age, sex, i in itertools.product([5, 30, 50, 70], ["female", "male"], range(6))
        ],
        columns=["age", "sex", "library"],
    )
    groups = libraries.folds(table)
    older = libraries.folds(table[table.age != 5])
    assert len(groups) == 6
    assert groups == libraries.folds(table.sample(frac=1, random_state=10))
    assert sorted(itertools.chain.from_iterable(groups)) == sorted(table.library)
    for all_ages, only_older in zip(groups, older, strict=True):
        assert len(all_ages) == 8
        assert len(only_older) == 6
        assert [name for name in all_ages if not name.startswith("5-")] == only_older
    with pytest.raises(ValueError, match="six libraries"):
        libraries.folds(table.iloc[1:])


def test_clock_collection_counts_biological_units(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    import clock_collection as collection

    table = pd.DataFrame({"age": [3] * 6 + [18] * 4, "animal": list("aaabbcdefg")})
    groups = collection.partition(table, "animal")
    assert len(groups) == 3
    assert sorted(itertools.chain.from_iterable(groups)) == list("abcdefg")
    for group in groups:
        assert set(table.age[table.animal.isin(group)]) == {3, 18}
    with pytest.raises(ValueError, match="three samples"):
        collection.partition(table[table.animal != "c"], "animal")
    with pytest.raises(ValueError, match="both time courses"):
        collection.partition(pd.DataFrame({"age": [1, 1, 3], "series": ["1", "2", "2"]}), "series")


def test_paper_notebook_defaults_to_preview(monkeypatch, tmp_path):
    pytest.importorskip("IPython")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(EXAMPLES))
    for key in ("TRAIN", "REPEAT", "ATLAS", "ADFCA", "PAPER", "FOLDS", "RAW", "OUT"):
        monkeypatch.delenv("CLOCKSMITH_" + key, raising=False)
    notebook = json.loads((EXAMPLES / "timeflies-paper.ipynb").read_text(encoding="utf8"))
    scope = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), cell["id"], "exec"), scope)
    assert not scope["TRAIN"]
    assert len(scope["plan"]) == 28
    assert not (tmp_path / "results").exists()


def test_comparison_notebook_on_synthetic_animals(monkeypatch, tmp_path):
    pytest.importorskip("shap")
    monkeypatch.chdir(tmp_path)
    notebook = json.loads((EXAMPLES / "compare-clocks.ipynb").read_text(encoding="utf8"))
    scope = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), cell["id"], "exec"), scope)
    scores = scope["scores"]
    assert scores["samples"].tolist() == [6, 6]
    assert scores["observations"].tolist() == [228, 228]
    assert len(scope["panel"].background) == len(scope["panel"].cells) == 24
    assert len(scope["stability"]) == 48
    assert scope["stability"].top_count.sum() == 54
    assert scope["stability"].in_reference.sum() == 18


def test_transfer_notebook_on_independent_animals(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLOCKSMITH_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    notebook = json.loads((EXAMPLES / "transfer.ipynb").read_text(encoding="utf8"))
    scope = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), cell["id"], "exec"), scope)
    assert scope["result"].predictions["animal"].nunique() == 9
    assert scope["bench"].scores.samples.tolist() == [18, 18, 18]
    assert len(scope["clock"].runs) == 3


def test_validation_notebook_reports_missing_dates_and_intervals(monkeypatch, tmp_path):
    monkeypatch.setenv("CLOCKSMITH_WORKSPACE", str(tmp_path))
    book = json.loads((EXAMPLES / "validate-a-clock.ipynb").read_text(encoding="utf8"))
    scope = {}
    for cell in book["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), cell["id"], "exec"), scope)
    assert scope["comparison"].scores.samples.eq(18).all()
    rows = scope["groups"]
    assert (
        rows.loc[(rows.method == "bounded") & (rows.held_group == "last"), "retained"].item() == 0
    )
    assert len(scope["intervals"]) == 6
    assert scope["intervals"].n_calibration.eq(12).all()
    assert "no supported controls in last" in scope["dates_report"].read_text(encoding="utf8")
    assert (scope["intervals_report"].parent / "prediction_intervals.csv").exists()
    assert scope["replication"].summary.measured.tolist() == [8, 8, 8]
    assert (scope["output"] / "replication" / "index.html").is_file()


def test_feature_panels_read_annotation_before_training(monkeypatch, tmp_path):
    import clocksmith as cs

    monkeypatch.syspath_prepend(str(EXAMPLES))
    import paper_panels as panels

    atlas = tmp_path / "cells.h5ad"
    cells = cs.datasets.synthetic()
    cells.var["type"] = ["coding", "RNA"] * 24
    cells.write_h5ad(atlas)
    plan = panels.feature_variants(
        annotation="type", version="v1", coding="coding", noncoding="RNA"
    )
    panels.check_features(atlas, plan)
    assert len(plan) == 15
    assert plan["variable-CNS-neuron"]["genes.highly_variable"] == 5000
    plan["coding-CNS-neuron"]["genes.types"] = ["absent"]
    with pytest.raises(cs.DataError, match="annotation types"):
        panels.check_features(atlas, plan)


def test_panels_require_matching_seeds_and_test_cells(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    import paper_figures as charts
    import paper_panels as panels

    panels_to_run = {"forest": {}, "logistic": {}}
    folders = [tmp_path / key for key in panels_to_run]
    for folder, ids in zip(folders, [["a", "b"], ["a", "c"]], strict=True):
        folder.mkdir()
        (folder / "run.json").write_text("{}")
        pd.DataFrame({"cell": ids}).to_csv(folder / "predictions.csv", index=False)
    scores = pd.DataFrame(
        {
            "variant": list(panels_to_run),
            "seed": [11, 42],
            "f1": 0.5,
            "cells": 2,
            "trained_on": "all",
            "cell_type": "all",
            "scored_on": "all",
            "folder": folders,
        }
    )
    coverage = panels.coverage(scores, panels_to_run, [42, 11])
    assert coverage.missing.tolist() == [[42], [11]]
    with pytest.raises(ValueError, match="Unequal seed"):
        charts._scores(scores, list(panels_to_run))
    scores["seed"] = 42
    both = pd.concat([scores, scores.assign(seed=11)])
    assert panels.coverage(both, panels_to_run, [42]).extra.tolist() == [[11], [11]]
    assert panels.coverage(both, panels_to_run, [42]).complete.all()
    with pytest.raises(ValueError, match="Different test cells"):
        panels.write_manifest(scores, tmp_path, panels_to_run, [42])
    pd.DataFrame({"cell": ["b", "a"]}).to_csv(folders[1] / "predictions.csv", index=False)
    assert panels.write_manifest(scores, tmp_path, panels_to_run, [42]).complete.all()
