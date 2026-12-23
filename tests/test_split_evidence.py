"""A score must describe the cells and groups it was actually tested on."""

import json

import numpy as np
import pandas as pd
import pytest

import clocksmith as cs
from clocksmith.cli import main
from clocksmith.data.holdout import held_out_mask
from tests.conftest import make_adata


@pytest.fixture
def atlas(project):
    cells = make_adata()
    cells.obs["library"] = np.repeat(list("abcdefgh"), 50)
    cells.obs["donor"] = np.repeat(["01", "1"], 200)
    cells.write_h5ad(project.data.file)
    return project.with_overrides({"model.name": "logistic", "evaluation.plots": False})


def test_whole_libraries_can_still_share_donors(atlas):
    cfg = atlas.with_overrides(
        {
            "holdout.group_by": "library",
            "holdout.test_groups": ["a", "g"],
            "holdout.validation_groups": ["b", "f"],
        }
    )
    run = cs.train(cfg)
    split = run.evaluation["split"]
    assert split["test_unit"] == split["validation_unit"] == "library"
    assert split["groups"]["library"] == {"tested": 2, "shared": 0}
    assert split["groups"]["donor"] == {"tested": 2, "shared": 2}
    path = run.run_dir.parent / "summary.csv"
    row = pd.read_csv(path).iloc[0]
    assert (row.test_unit, row.weighting, row.group_column) == ("library", "cell", "library")
    assert (row.test_cells, row.test_groups, row.shared_groups) == (100, 2, 0)


def test_random_split_reports_actual_overlap_after_filters(atlas):
    run = cs.train(atlas, where={"library": ["a", "e"]})
    split = run.evaluation["split"]
    assert split["test_unit"] == split["validation_unit"] == "cell"
    assert split["groups"]["library"] == {"tested": 2, "shared": 2}
    # Compare against the original training pool, even under a different scoring filter.
    other = cs.evaluate(run.run_dir, where={"library": ["b", "g"]})
    assert other["split"]["groups"]["library"] == {"tested": 2, "shared": 0}
    assert other["split"]["groups"]["donor"] == {"tested": 2, "shared": 2}
    assert cs.runs(run.run_dir.parent).iloc[0].shared_groups == 2


def test_test_and_validation_units_can_differ(atlas):
    run = cs.train(atlas.with_overrides({"holdout.group_by": "library"}))
    split = run.evaluation["split"]
    assert split["test_unit"] == "library"
    assert split["validation_unit"] == "cell"
    assert split["groups"]["library"]["shared"] == 0


@pytest.mark.parametrize("change", ["force", "missing", "changed_counts"])
def test_rescoring_stale_inputs_preserves_old_results(atlas, change):
    folder = cs.train(atlas).run_dir
    split = folder.parent / "split.json"
    saved = {p: p.read_bytes() for p in (folder / "metrics.json", folder / "predictions.csv")}
    if change == "force":
        cs.create_holdout(atlas.with_overrides({"seed": 71}), force=True)
    elif change == "missing":
        split.unlink()
    else:
        make_adata(seed=43).write_h5ad(atlas.data.file)
    with pytest.raises(cs.DataError, match=r"split|verify input"):
        cs.evaluate(folder)
    assert saved == {p: p.read_bytes() for p in saved}
    assert split.exists() == (change != "missing")


def test_group_labels_cannot_change_to_bridge_a_saved_split(atlas):
    cfg = atlas.with_overrides({"holdout.group_by": "library"})
    cells = make_adata()
    cells.obs["library"] = np.repeat(list("abcdefgh"), 50)
    mask = held_out_mask(cfg, cells)
    cells.obs.loc[cells.obs.index[mask][0], "library"] = cells.obs.library[~mask].iloc[0]
    with pytest.raises(cs.DataError, match="membership"):
        held_out_mask(cfg, cells)


@pytest.mark.parametrize("bad", ["", " ", " a "])
def test_explicit_group_ids_must_be_unambiguous(atlas, bad):
    cells = make_adata()
    cells.obs["library"] = np.repeat(list("abcdefgh"), 50)
    cells.obs.loc["cell_0", "library"] = bad
    with pytest.raises(cs.DataError, match="whitespace"):
        held_out_mask(atlas.with_overrides({"holdout.group_by": "library"}), cells)


def test_unknown_group_overlap_is_distinct_from_zero(project):
    run = cs.train(project, model="logistic", settings={"evaluation.plots": False})
    assert run.evaluation["split"]["groups"] == {}
    row = cs.runs(run.run_dir.parent).iloc[0]
    assert row.test_unit == "cell"
    assert pd.isna(row.shared_groups)
    metrics = run.run_dir / "metrics.json"
    old = json.loads(metrics.read_text())
    old.pop("split")
    metrics.write_text(json.dumps(old))
    row = cs.runs(run.run_dir.parent).iloc[0]
    assert row.test_unit == "unknown"
    assert pd.isna(row.shared_groups)
    assert row.held_out_accuracy == run.evaluation["accuracy"]


def test_cannot_bypass_the_holdout_by_passing_the_training_file_as_external(atlas):
    run = cs.train(atlas)
    with pytest.raises(cs.DataError, match="training file"):
        cs.evaluate(run.run_dir, data=atlas.data.file)
    assert not (run.run_dir / "evaluations").exists()


@pytest.mark.parametrize("copy", ["file", "memory", "reordered"])
def test_copies_of_the_training_matrix_cannot_be_scored_as_external(atlas, tmp_path, copy):
    import anndata as ad

    run = cs.train(atlas)
    cells = ad.read_h5ad(atlas.data.file)
    if copy == "file":
        data = tmp_path / "other.h5ad"
        cells.write_h5ad(data)
    elif copy == "reordered":
        data = cells[::-1, ::-1].copy()
        data.X = data.X.toarray().astype(float)
    else:
        data = cells
    with pytest.raises(cs.DataError, match="copy of the training matrix"):
        cs.evaluate(run.run_dir, data=data)


def test_best_distinguishes_different_columns_with_the_same_cell_type_name(atlas):
    cells = make_adata()
    cells.obs["second"] = (
        cells.obs["afca_annotation_broad"].astype(str).map({"glia": "neuron", "neuron": "glia"})
    )
    cells.write_h5ad(atlas.data.file)
    first = atlas.with_overrides({"data.cell_type": "glia"})
    second = first.with_overrides({"data.cell_type_column": "second"})
    a = cs.train(first)
    b = cs.train(second)
    assert cs.find_run(first, "best") == a.run_dir
    assert cs.find_run(second, "best") == b.run_dir


def test_best_excludes_a_fit_when_its_file_has_been_replaced(atlas, capsys):
    older = cs.train(atlas).run_dir
    make_adata(seed=43).write_h5ad(atlas.data.file)
    with pytest.raises(cs.DataError, match="input"):
        cs.find_run(atlas, "best")
    assert not cs.runs(atlas).best.any()
    assert cs.find_run(atlas, older.name) == older
    capsys.readouterr()
    assert main(["runs", "-c", str(older / "config.yaml")]) == 0
    assert "different" in capsys.readouterr().out
    newer = cs.train(atlas).run_dir
    summary = pd.read_csv(older.parent / "summary.csv").set_index("run")
    assert not summary.loc[older.name, "best"]
    assert summary.loc[newer.name, "best"]


def test_external_data_is_never_assumed_independent(atlas, tmp_path):
    run = cs.train(atlas)
    external = tmp_path / "external.h5ad"
    make_adata(seed=52).write_h5ad(external)
    scores = cs.evaluate(run.run_dir, data=external)
    assert scores["split"]["test_unit"] == "external"
    assert scores["split"]["groups"] == {}
    assert scores["n_cells"] == 400


def test_console_names_the_test_unit_and_shows_overlap(atlas, capsys):
    args = [
        str(atlas.data.file),
        "--model",
        "logistic",
        "-s",
        "holdout.n_cells=100",
        "-s",
        f"output.root={atlas.output.root}",
        "-s",
        "evaluation.plots=false",
    ]
    assert main(["train", *args]) == 0
    message = capsys.readouterr().out
    assert "library" in message
    assert "8/8" in message
    assert "shared" in message


def test_timeflies_counts_library_suffixes_without_changing_the_split(tmp_path):
    cells = make_adata()
    cells.obs_names = [f"AGCT-{i:x}__lib{i % 4}" for i in range(len(cells))]
    run = cs.train(
        cells,
        preset="timeflies",
        model="logistic",
        dataset="fly",
        output=tmp_path,
        settings={"evaluation.plots": False},
    )
    assert run.evaluation["split"]["test_unit"] == "cell"
    assert run.evaluation["split"]["groups"]["library"] == {"tested": 4, "shared": 4}
    assert "library" not in cells.obs


def test_incomplete_or_ambiguous_ids_do_not_imply_zero_overlap(atlas, caplog):
    cells = make_adata()
    cells.obs["animal"] = ["x"] * (len(cells) - 1) + [None]
    run = cs.train(cells, config=atlas, settings={"evaluation.library_pattern": r"(lib.+)"})
    assert run.evaluation["split"]["groups"] == {}
    assert "Cannot measure overlap for animal" in caplog.text
    assert "Cannot measure overlap for library" in caplog.text


@pytest.mark.parametrize("bad", ["a", "["])
def test_invalid_reporting_pattern_is_rejected(bad):
    with pytest.raises(cs.ConfigError, match="library_pattern"):
        cs.load_config(overrides={"evaluation.library_pattern": bad})


def test_best_excludes_runs_from_a_replaced_split(atlas):
    first = cs.train(atlas)
    cs.create_holdout(atlas.with_overrides({"seed": 89}), force=True)
    with pytest.raises(cs.DataError, match="saved split changed"):
        cs.find_run(atlas, "best")
    second = cs.train(atlas)
    table = cs.runs(atlas).set_index("run")
    assert table.loc[first.run_dir.name, "split_status"] == "changed"
    assert not table.loc[first.run_dir.name, "best"]
    assert table.loc[second.run_dir.name, "split_status"] == "current"
    assert cs.find_run(atlas, "best") == second.run_dir
