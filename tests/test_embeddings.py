"""Paired transfer of external features with one prediction per independent sample."""

import json

import numpy as np
import pandas as pd
import pytest

import clocksmith as cs


def demo():
    cells = cs.datasets.synthetic()
    study = cs.prepare(
        cells, age="age", sample="animal", layer="X", units="months", preprocessing="raw"
    )
    vec = pd.DataFrame(np.asarray(cells.X)[:, :4] - 1.5, index=cells.obs_names)
    return study, vec


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_permuted_embedding_ids_and_matched_units(tmp_path, task):
    study, vec = demo()
    result = cs.embedding_benchmark(
        study,
        {"fixed": vec, "reordered": vec.iloc[::-1]},
        provenance={"fixed": "fixed v1", "reordered": "fixed v1"},
        task=task,
        folds=3,
        output=tmp_path,
    )
    a, b = result.predictions["fixed"], result.predictions["reordered"]
    pd.testing.assert_frame_equal(a.predictions, b.predictions)
    assert set(result.scores.index) == {"fixed", "reordered", "pseudobulk", "depth"}
    assert result.scores.samples.eq(18).all()
    assert a.predictions.index.is_unique
    assert a.predictions.clocksmith_fold.nunique() == 3
    saved = json.loads((tmp_path / "inputs.json").read_text())
    assert saved["encoder_training_verified"] is False
    assert set(saved["input_sha256"]) == set(result.predictions)
    assert saved["input_sha256"]["fixed"] == saved["input_sha256"]["reordered"]


def test_changed_validation_coordinates_do_not_affect_test_predictions():
    study, vec = demo()

    def predict():
        return cs.embedding_benchmark(study, {"fixed": vec}, provenance={"fixed": "v1"}, folds=3)

    original = predict()
    fold = original.manifest["folds"][0]
    vec.loc[study.cells.obs.animal.isin(fold["validation"]), :] += 5000
    changed = predict()
    ids = list(fold["test"])
    pd.testing.assert_frame_equal(
        original.predictions["fixed"].predictions.loc[ids],
        changed.predictions["fixed"].predictions.loc[ids],
    )


def test_reject_incomplete_or_ambiguous_embeddings():
    study, vec = demo()
    with pytest.raises(cs.DataError, match="provenance"):
        cs.embedding_benchmark(study, {"model": vec}, provenance={})
    for bad in [vec.iloc[:-1], pd.concat([vec, vec.iloc[:1]]), vec.assign(bad=np.inf)]:
        with pytest.raises(cs.DataError, match="Embedding"):
            cs.embedding_benchmark(study, {"model": bad}, provenance={"model": "v1"})


def test_changed_encoder_cannot_overwrite_an_earlier_comparison(tmp_path):
    study, vec = demo()
    cs.embedding_benchmark(study, {"model": vec}, provenance={"model": "v1"}, output=tmp_path)
    before = (tmp_path / "scores.csv").read_bytes()
    with pytest.raises(cs.DataError, match="new embedding output"):
        cs.embedding_benchmark(
            study, {"model": vec * 2}, provenance={"model": "v2"}, output=tmp_path
        )
    assert (tmp_path / "scores.csv").read_bytes() == before
