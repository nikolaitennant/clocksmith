"""Use a small study to check the benchmark's two recipes and safe resumption."""

import json

import pytest
from examples import timeflies_accuracy

import clocksmith
from tests.conftest import make_adata


@pytest.mark.parametrize("recipe", ["paper", "december"])
def test_benchmark_tracks_split_counts_and_refuses_changed_inputs(tmp_path, monkeypatch, recipe):
    monkeypatch.setattr(timeflies_accuracy, "SEEDS", (42, 11))
    atlas = tmp_path / "atlas.h5ad"
    cells = make_adata()
    cells.write_h5ad(atlas)
    output = tmp_path / "benchmark"
    root = output / f"timeflies-{recipe}"
    scores = timeflies_accuracy.benchmark(atlas, output, recipe, "cpu")
    assert len(scores) == 2
    saved = json.loads((root / "accuracy.json").read_text())
    assert [row["accuracy"] for row in saved["runs"]] == scores
    assert saved["mean"] == pytest.approx(sum(scores) / len(scores))
    for row in saved["runs"]:
        assert row["test_unit"] == "cell"
        assert row["weighting"] == "cell"
        assert row["shared_groups"] is None
        if recipe == "paper":
            assert (row["train"], row["validation"], row["test"]) == (320, 40, 40)
        else:
            assert row["train"] + row["validation"] + row["test"] == (cells.obs.sex != "mix").sum()
            assert row["validation"] < 40
    assert timeflies_accuracy.benchmark(atlas, output, recipe, "cpu") == scores
    assert len(list(root.glob("*/run.json"))) == 2
    split = root / "split.json"
    split.write_bytes(split.read_bytes() + b"\n")
    with pytest.raises(clocksmith.DataError, match="changed"):
        timeflies_accuracy.benchmark(atlas, output, recipe, "cpu")
