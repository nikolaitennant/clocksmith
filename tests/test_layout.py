"""Where data come from and where results go."""

import json
import logging

import pandas as pd
import pytest

import clocksmith
from clocksmith.cli import main
from tests.conftest import make_adata

FAST = {"training.epochs": 6, "device": "cpu", "holdout.n_cells": 100}


@pytest.fixture
def cells_file(tmp_path):
    path = tmp_path / "fly_head.h5ad"
    make_adata().write_h5ad(path)
    return path


@pytest.fixture
def results(tmp_path):
    return tmp_path / "results"


def train(data, results, settings=None, **shortcuts):
    return clocksmith.train(
        data, output=results, settings={**FAST, **(settings or {})}, **shortcuts
    )


def held_out_names(dataset_dir):
    return set(json.loads((dataset_dir / "split.json").read_text())["held_out"])


def test_a_file_is_all_training_needs(cells_file, results):
    run = train(cells_file, results)

    dataset_dir = results / "fly_head"
    assert run.run_dir.parent == dataset_dir
    assert run.run_dir.name.startswith("age-all-cells-cnn-")
    assert len(held_out_names(dataset_dir)) == 100
    assert run.evaluation["accuracy"] > 0.9
    assert len(pd.read_csv(dataset_dir / "summary.csv")) == 1


def test_held_out_cells_are_never_trained_on(cells_file, results):
    run = train(cells_file, results, sex="female")

    held_out = held_out_names(results / "fly_head")
    scored = set(pd.read_csv(run.run_dir / "predictions.csv", index_col=0).index)
    record = json.loads((run.run_dir / "run.json").read_text())
    females = make_adata().obs["sex"] == "female"
    trainable = females & ~make_adata().obs_names.isin(held_out)

    assert scored <= held_out
    assert record["n_train_cells"] + record["n_validation_cells"] == int(trainable.sum())


def test_the_split_is_chosen_once_and_kept(cells_file, results):
    train(cells_file, results)
    first = held_out_names(results / "fly_head")
    train(cells_file, results, model="mlp", seed=7)

    assert held_out_names(results / "fly_head") == first


def test_a_changed_holdout_size_keeps_the_split_and_notes_it(cells_file, results, caplog):
    caplog.set_level(logging.INFO, logger="clocksmith")
    train(cells_file, results)
    clocksmith.train(
        cells_file, output=results, settings={**FAST, "holdout.n_cells": 50}, evaluate_after=False
    )

    assert len(held_out_names(results / "fly_head")) == 100
    assert "Kept the existing split" in caplog.text
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


def test_requesting_groups_cannot_reuse_a_cell_split(cells_file, results):
    train(cells_file, results)
    original = (results / "fly_head" / "split.json").read_bytes()
    with pytest.raises(clocksmith.DataError, match=r"group_by.*data\.name"):
        clocksmith.train(
            cells_file,
            output=results,
            settings={**FAST, "holdout.group_by": "genotype"},
            evaluate_after=False,
        )
    assert (results / "fly_head" / "split.json").read_bytes() == original
    assert len(list(results.rglob("run.json"))) == 1


def test_a_split_from_another_dataset_of_the_same_name_is_refused(cells_file, results, tmp_path):
    train(cells_file, results)
    other = tmp_path / "other" / "fly_head.h5ad"
    other.parent.mkdir()
    make_adata(300, seed=4).write_h5ad(other)

    with pytest.raises(clocksmith.DataError, match=r"split\.json"):
        train(other, results)


def test_an_anndata_from_memory_works_and_must_be_passed_again(results):
    cells = make_adata()
    run = train(cells, results, dataset="blood")

    assert run.run_dir.parent == results / "blood"
    with pytest.raises(clocksmith.DataError, match="pass the cells"):
        clocksmith.evaluate(run.run_dir, device="cpu")
    assert clocksmith.evaluate(run.run_dir, cells, device="cpu")["accuracy"] > 0.9


def test_run_names_say_what_was_predicted_on_which_cells_with_which_model(cells_file, results):
    run = train(cells_file, results, model="mlp", sex="male")
    assert run.run_dir.name.startswith("age-males-mlp-")


def test_best_is_the_top_validation_score_among_runs_on_the_same_cells(cells_file, results):
    weak = train(
        cells_file,
        results,
        model="mlp",
        settings={"training.epochs": 1, "training.learning_rate": 1e-7},
    )
    strong = train(cells_file, results, model="logistic")
    other_cells = train(cells_file, results, model="logistic", sex="male")
    config = clocksmith.load_config(
        overrides={"data.file": str(cells_file), "output.root": str(results)}
    )

    assert clocksmith.find_run(config, "best") == strong.run_dir
    assert clocksmith.find_run(config, "latest") == other_cells.run_dir
    table = clocksmith.runs(config)
    assert table.loc[table["best"], "run"].tolist() == sorted(
        [strong.run_dir.name, other_cells.run_dir.name]
    )
    assert weak.run_dir.name in set(table["run"])


def test_find_run_is_described_the_way_train_is(cells_file, results):
    males = train(cells_file, results, model="logistic", sex="male")
    train(cells_file, results, model="logistic")

    found = clocksmith.find_run(cells_file, "best", sex="male", output=results)
    assert found == males.run_dir


def test_runs_lists_every_run_with_its_type_and_scores(cells_file, results):
    train(cells_file, results)
    train(cells_file, results, model="logistic", sex="female")
    table = clocksmith.runs(results / "fly_head")

    assert list(table[["target", "cells", "model"]].itertuples(index=False, name=None)) == [
        ("age", "all-cells", "cnn"),
        ("age", "females", "logistic"),
    ]
    assert {"validation_accuracy", "held_out_accuracy", "best"} <= set(table.columns)


def test_gene_lists_are_read_from_the_paths_in_the_config(cells_file, results, tmp_path):
    sex_list = tmp_path / "sex.csv"
    sex_list.write_text("gene_1\ngene_2\n")
    auto_list = tmp_path / "autosomal.csv"
    auto_list.write_text("\n".join(f"gene_{i}" for i in range(3, 60)) + "\n")
    settings = {
        **FAST,
        "genes.remove_sex": True,
        "genes.sex_genes": str(sex_list),
        "genes.autosomal_genes": str(auto_list),
    }
    run = clocksmith.train(cells_file, output=results, settings=settings, model="logistic")

    _, preprocessor, _ = clocksmith.load_run(run.run_dir, device="cpu")
    assert not {"gene_1", "gene_2"} & set(preprocessor.genes)


def test_the_command_line_trains_from_a_file_and_evaluates_the_best_run(
    cells_file, results, capsys
):
    common = ["-s", f"output.root={results}", "-s", "device=cpu", "-s", "holdout.n_cells=100"]
    assert main(["train", str(cells_file), "--model", "logistic", *common]) == 0
    assert main(["evaluate", "best", "-s", f"data.file={cells_file}", *common]) == 0
    assert "held-out" in capsys.readouterr().out
    assert main(["runs", "-s", f"data.file={cells_file}", *common]) == 0
    assert "age-all-cells-logistic" in capsys.readouterr().out


def test_data_without_an_age_column_needs_only_the_target(tmp_path, results):
    cells = make_adata()
    cells.obs = cells.obs.rename(columns={"age": "stage"})
    path = tmp_path / "embryo.h5ad"
    cells.write_h5ad(path)

    run = train(path, results, target="stage", model="logistic")

    split = json.loads((results / "embryo" / "split.json").read_text())
    assert split["settings"]["stratify_by"] == ["stage"]
    assert run.evaluation["accuracy"] > 0.9


def test_counts_can_come_from_a_layer(tmp_path, results):
    cells = make_adata()
    cells.layers["counts"] = cells.X.copy()
    cells.X = cells.X * 0  # as if X held something else
    path = tmp_path / "layered.h5ad"
    cells.write_h5ad(path)

    run = train(path, results, settings={"data.layer": "counts"}, model="logistic")
    assert run.evaluation["accuracy"] > 0.9

    with pytest.raises(clocksmith.DataError, match=r"data\.layer.*'raw'.*counts"):
        train(path, results, settings={"data.layer": "raw"})


def test_runs_accepts_the_data_file_itself(cells_file, results, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    clocksmith.train(cells_file, settings=FAST, model="logistic")
    table = clocksmith.runs(cells_file)
    assert list(table["model"]) == ["logistic"]


def test_old_runs_excluding_mixed_cells_are_ranked_separately(cells_file, results):
    previous = train(cells_file, results, settings={"data.include_mixed_sex": False})
    path = previous.run_dir / "run.json"
    record = json.loads(path.read_text())
    record.pop("include_mixed_sex")
    record["cells"] = "all-cells"
    path.write_text(json.dumps(record))
    current = train(cells_file, results)

    table = clocksmith.runs(results / "fly_head").set_index("run")
    assert table.loc[previous.run_dir.name, "cells"] == "no-mixed-sex"
    assert table.loc[current.run_dir.name, "cells"] == "all-cells"
    assert table["best"].all()
    assert clocksmith.find_run(cells_file, "best", output=results) == current.run_dir


def test_timeflies_preset_uses_the_paper_split_on_a_fresh_dataset(cells_file, results):
    run = clocksmith.train(cells_file, output=results, preset="timeflies", device="cpu", epochs=1)
    record = json.loads((run.run_dir / "run.json").read_text())
    assert record["n_train_cells"] == 320
    assert record["n_validation_cells"] == 40
    assert run.evaluation["n_cells"] == 40
    held_out = held_out_names(run.run_dir.parent)
    assert set(pd.read_csv(run.run_dir / "predictions.csv", index_col=0).index) == held_out
