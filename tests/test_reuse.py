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


@pytest.mark.parametrize("other_fitted", [False, True])
def test_evaluate_selects_the_source_run_before_opening_the_query(quick, tmp_path, other_fitted):
    source = quick.with_overrides({"model.name": "logistic"})
    run = clocksmith.train(source)
    cfg = tmp_path / "source.yaml"
    cfg.write_text(yaml.safe_dump(source.to_dict()))
    other = tmp_path / "second.h5ad"
    make_adata(seed=19).write_h5ad(other)
    if other_fitted:
        clocksmith.train(source.with_overrides({"data.file": str(other)}))
    assert main(["evaluate", "best", "-c", str(cfg), "--data", str(other)]) == 0
    assert (run.run_dir / "evaluations/second/metrics.json").exists()
    assert not list((source.output.root / "second").glob("*/evaluations/*/metrics.json"))


def test_predict_uses_the_training_layer_and_allows_an_explicit_query_layer(quick, tmp_path):
    data = make_adata()
    data.layers["counts"] = data.X.copy()
    data.write_h5ad(quick.data.file)
    run = clocksmith.train(quick, settings={"data.layer": "counts"}, model="logistic")
    query = make_adata(seed=7)
    expected = clocksmith.predict(run.run_dir, query, layer="X")
    query.layers["counts"] = query.X.copy()
    query.X = query.X[:, ::-1].copy()
    pd.testing.assert_frame_equal(clocksmith.predict(run.run_dir, query), expected)
    pd.testing.assert_frame_equal(
        clocksmith.load_clock(run.run_dir).predict(query, layer="counts"),
        expected,
        check_dtype=False,
        rtol=1e-6,
        atol=1e-7,
    )
    path = tmp_path / "query.h5ad"
    query.write_h5ad(path)
    result = tmp_path / "predictions.csv"
    assert main(["predict", str(path), "--run", str(run.run_dir), "-o", str(result)]) == 0
    assert (
        pd.read_csv(result).predicted.astype(str).tolist()
        == expected.predicted.astype(str).tolist()
    )
    del query.layers["counts"]
    with pytest.raises(clocksmith.DataError, match="counts"):
        clocksmith.predict(run.run_dir, query)


@pytest.mark.parametrize("reserved", ["X", "raw"])
def test_training_and_prediction_agree_on_reserved_sources(quick, reserved):
    data = make_adata()
    if reserved == "raw":
        data.raw = data.copy()
    data.layers[reserved] = data.X.copy()
    data.write_h5ad(quick.data.file)
    with pytest.raises(clocksmith.DataError, match="layer"):
        clocksmith.train(quick, settings={"data.layer": reserved}, model="logistic")


def test_predict_requires_an_unambiguous_query(quick):
    run = clocksmith.train(quick, model="logistic")
    query = make_adata(seed=7)
    query.layers["counts"] = query.X.copy()
    with pytest.raises(clocksmith.DataError, match="layer"):
        clocksmith.predict(run.run_dir, query)
    with pytest.raises(clocksmith.DataError, match="layer"):
        clocksmith.evaluate(run.run_dir, data=query)
