import hashlib
import json
import zipfile

import pandas as pd
import pytest
import yaml

import clocksmith
from clocksmith.cli import main
from tests.conftest import make_adata


@pytest.fixture
def trained(project):
    clocksmith.create_holdout(project)
    return clocksmith.train(project, name="clock").run_dir


@pytest.fixture
def archive(trained, tmp_path):
    path = tmp_path / "clock.zip"
    clocksmith.export_clock(trained, path, name="Test clock", description="Synthetic ages")
    return path


@pytest.fixture
def cache(tmp_path, monkeypatch):
    directory = tmp_path / "cache"
    monkeypatch.setenv("CLOCKSMITH_CACHE", str(directory))
    return directory


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_export_preserves_the_raw_layer_name(project, tmp_path, cache):
    cells = make_adata()
    cells.layers["counts"] = cells.X.copy()
    cells.X = cells.X * 0
    cells.write_h5ad(project.data.file)
    run = clocksmith.train(
        project.with_overrides({"data.layer": "counts", "model.name": "logistic"})
    )
    path = tmp_path / "layer.zip"
    clocksmith.export_clock(
        run.run_dir, path, name="Layer test", description="Synthetic", trust_local_estimator=True
    )
    fetched = clocksmith.fetch_clock(path)
    pd.testing.assert_frame_equal(
        clocksmith.predict(fetched, cells), clocksmith.predict(run.run_dir, cells)
    )


def test_a_fetched_clock_predicts_exactly_like_the_run_it_came_from(trained, archive, cache):
    run_dir = clocksmith.fetch_clock(archive)
    cells = make_adata(40, seed=3)

    original = clocksmith.predict(trained, cells, device="cpu")
    fetched = clocksmith.predict(run_dir, cells, device="cpu")

    pd.testing.assert_frame_equal(original, fetched)
    assert run_dir.is_relative_to(cache)


def test_export_returns_the_checksum_and_is_reproducible(trained, tmp_path):
    first, second = tmp_path / "a.zip", tmp_path / "b.zip"
    digest = clocksmith.export_clock(trained, first, name="Test clock")
    clocksmith.export_clock(trained, second, name="Test clock")

    assert digest == sha256(first) == sha256(second)


def test_the_archive_holds_no_local_paths_and_a_model_card(archive):
    with zipfile.ZipFile(archive) as packed:
        names = set(packed.namelist())
        config = yaml.safe_load(packed.read("config.yaml"))
        card = packed.read("MODEL_CARD.md").decode()

    assert {"config.yaml", "preprocessor.json", "run.json", "model.pt", "MODEL_CARD.md"} <= names
    assert "predictions.csv" not in names
    assert config["data"]["file"] is None
    assert config["output"]["root"] == "results"
    assert "Test clock" in card
    assert "Synthetic ages" in card
    assert "accuracy" in card


def test_a_checksum_mismatch_is_refused_and_leaves_nothing_behind(archive, cache):
    with pytest.raises(clocksmith.ClocksmithError, match="checksum"):
        clocksmith.fetch_clock(archive, sha256="0" * 64)

    assert not any(cache.glob("*/config.yaml"))


def test_a_url_with_its_checksum_is_downloaded_once(archive, cache):
    url = archive.as_uri()
    digest = sha256(archive)
    first = clocksmith.fetch_clock(url, sha256=digest)
    archive.unlink()

    # The second call is served from the cache: the file it came from is gone.
    assert clocksmith.fetch_clock(url, sha256=digest) == first


def test_archives_that_write_outside_their_folder_are_refused(tmp_path, cache):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as packed:
        packed.writestr("config.yaml", "{}")
        packed.writestr("../escape.txt", "no")

    with pytest.raises(clocksmith.ClocksmithError, match=r"escape\.txt"):
        clocksmith.fetch_clock(bad)
    assert not (cache.parent / "escape.txt").exists()


def test_an_unpublished_clock_says_how_to_use_a_local_copy(cache):
    with pytest.raises(clocksmith.ClocksmithError, match="not been published"):
        clocksmith.fetch_clock("timeflies")


def test_an_unknown_name_lists_the_known_clocks(cache):
    with pytest.raises(clocksmith.ClocksmithError, match="timeflies"):
        clocksmith.fetch_clock("earlybird")


def test_models_stored_with_pickle_cannot_be_exported(project, tmp_path):
    clocksmith.create_holdout(project)
    run_dir = clocksmith.train(
        project.with_overrides({"model.name": "logistic"}), name="lr"
    ).run_dir

    with pytest.raises(clocksmith.ClocksmithError, match="pickle"):
        clocksmith.export_clock(run_dir, tmp_path / "lr.zip", name="Logistic")


def test_the_command_line_exports_and_uses_an_archive(trained, tmp_path, cache, capsys):
    path = tmp_path / "cli.zip"
    assert main(["export", str(trained), "-o", str(path), "--name", "CLI clock"]) == 0
    assert sha256(path) in capsys.readouterr().out

    cells = tmp_path / "cells.h5ad"
    make_adata(25, seed=8).write_h5ad(cells)
    output = tmp_path / "scored.csv"
    assert main(["predict", str(cells), "--run", str(path), "-o", str(output)]) == 0
    assert len(pd.read_csv(output)) == 25


def test_a_score_of_zero_still_appears_on_the_model_card(trained, tmp_path):
    metrics = json.loads((trained / "metrics.json").read_text())
    metrics["accuracy"] = 0.0
    (trained / "metrics.json").write_text(json.dumps(metrics))
    path = tmp_path / "zero.zip"
    clocksmith.export_clock(trained, path, name="Zero")

    with zipfile.ZipFile(path) as packed:
        assert "| accuracy | 0.0000 |" in packed.read("MODEL_CARD.md").decode()
