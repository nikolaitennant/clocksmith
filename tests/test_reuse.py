"""Rerunning work that has already been done, and scoring clocks on other cells."""

import json
import logging

import pandas as pd
import pytest
import yaml

import clocksmith
from clocksmith import results, search
from clocksmith.cli import main
from clocksmith.data import io
from tests.conftest import make_adata

FAST = {"training.epochs": 4}


@pytest.fixture
def quick(project):
    return project.with_overrides(FAST)


def run_folders(config):
    return sorted(path.name for path in io.dataset_dir(config).glob("*/run.json"))


def test_unfiltered_fits_keep_their_original_fingerprint():
    config = clocksmith.load_config()
    # Recorded from the 0.3.0 wheel. Rebuilding the old config from today's
    # defaults would include fields that didn't exist when the run was saved.
    saved = "547d93e9c50beb9d"
    assert results.fingerprint(config) == saved
    report = config.with_overrides({"evaluation.library_pattern": "_(.+)$"})
    assert results.fingerprint(report) != saved
    archived = clocksmith.load_config(
        preset="timeflies", overrides={"evaluation.library_pattern": None}
    )
    assert results.fingerprint(archived) == "f3da8cedbf7ff169"
    selected = config.with_overrides({"genes.include": ["A"], "genes.version": "v1"})
    assert results.fingerprint(selected) != saved
    shuffled = config.with_overrides({"genes.shuffle": True})
    zero = shuffled.with_overrides({"genes.shuffle_seed": 0})
    assert results.fingerprint(zero) != results.fingerprint(shuffled)


def test_an_identical_finished_run_is_skipped_when_asked(quick, caplog):
    caplog.set_level(logging.INFO, logger="clocksmith")
    first = clocksmith.train(quick, skip_existing=True)
    again = clocksmith.train(quick, skip_existing=True)

    assert again.run_dir == first.run_dir
    assert again.evaluation == first.evaluation
    assert len(run_folders(quick)) == 1
    assert "already finished" in caplog.text


def test_a_run_with_different_settings_is_not_skipped(quick):
    clocksmith.train(quick, skip_existing=True)
    clocksmith.train(quick, skip_existing=True, seed=7)
    assert len(run_folders(quick)) == 2


def test_without_skip_existing_a_run_is_always_trained(quick):
    clocksmith.train(quick)
    clocksmith.train(quick)
    assert len(run_folders(quick)) == 2


def test_an_unevaluated_run_does_not_count_as_finished(quick):
    clocksmith.train(quick, evaluate_after=False)
    result = clocksmith.train(quick, skip_existing=True)
    assert result.evaluation is not None
    assert len(run_folders(quick)) == 2


def test_a_comparison_run_again_skips_the_variants_already_done(quick, tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(quick.to_dict()))
    spec = tmp_path / "models.yaml"
    spec.write_text(yaml.safe_dump({"base": "base.yaml", "runs": {"mlp": {"model.name": "mlp"}}}))

    first = search.compare(spec)
    second = search.compare(spec)

    pd.testing.assert_frame_equal(first, second)
    assert len(run_folders(quick)) == 1


def test_a_comparison_file_can_name_its_data_file(tmp_path):
    make_adata().write_h5ad(tmp_path / "heads.h5ad")
    spec = tmp_path / "models.yaml"
    spec.write_text("data: heads.h5ad\nruns:\n  logistic: {model.name: logistic}\n")
    settings = {"output.root": str(tmp_path / "results"), "holdout.n_cells": 100}

    table = search.compare(spec, settings)

    assert (tmp_path / "results" / "heads" / "models.csv").exists()
    assert list(table.index) == ["logistic"]


def test_a_clock_is_scored_on_other_cells_of_its_dataset(quick):
    run = clocksmith.train(quick, sex="female", model="mlp")
    before = (run.run_dir / "metrics.json").read_text()

    scores = clocksmith.evaluate(run.run_dir, device="cpu", sex="male")

    out = run.run_dir / "evaluations" / "males"
    assert json.loads((out / "metrics.json").read_text())["accuracy"] == scores["accuracy"]
    predictions = pd.read_csv(out / "predictions.csv", index_col=0)
    assert set(predictions["sex"]) == {"male"}
    held_out = set(json.loads((io.dataset_dir(quick) / "split.json").read_text())["held_out"])
    assert set(predictions.index) <= held_out
    assert (run.run_dir / "metrics.json").read_text() == before


def test_a_clock_is_scored_on_every_cell_of_another_dataset(quick, tmp_path):
    run = clocksmith.train(quick, model="mlp")
    other = tmp_path / "other_lab.h5ad"
    make_adata(120, seed=11).write_h5ad(other)

    scores = clocksmith.evaluate(run.run_dir, data=other, device="cpu")

    out = run.run_dir / "evaluations" / "other_lab"
    assert (out / "metrics.json").exists()
    assert scores["n_cells"] == 120
    assert not (quick.output.root / "other_lab" / "split.json").exists()


def test_the_command_line_scores_a_run_on_other_cells(quick, tmp_path, capsys):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(quick.to_dict()))
    assert main(["train", "-c", str(config_file), "-s", "data.sex=female", "--model", "mlp"]) == 0
    capsys.readouterr()

    assert main(["evaluate", "latest", "-c", str(config_file), "--sex", "male"]) == 0
    out = capsys.readouterr().out
    assert "held-out" in out
    assert "evaluations" in out
