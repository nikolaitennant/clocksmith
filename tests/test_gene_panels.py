"""Gene annotations, matching, and effect directions."""

import json

import numpy as np
import pandas as pd
import pytest

import clocksmith as cs
from clocksmith.data.genes import select_genes


def test_freeze_ranks_before_intersection():
    genes = pd.Series([8, 6, 9, 4, 5, 3], index=["nan", "a", "absent", "test", "b", "c"])
    diff = pd.DataFrame(
        {
            "gene": ["a", "nan", "test", "b", "c"],
            "logfoldchanges": [-1, 2, 3, 0, -8],
            "q": [0.01, 0.02, 0.05, np.nan, 0.04],
        }
    )
    out = cs.directional_overlap(genes, diff, top=5)
    assert out.gene.tolist() == ["absent", "nan", "a", "b", "test"]
    assert out.direction.tolist() == ["unmeasured", "up", "down", "untested", "outside cutoff"]
    assert out.common_genes.eq(5).all()
    out = cs.directional_overlap(genes, diff, top=2, universe={"c", "a"})
    assert out.direction.tolist() == ["unmeasured", "outside universe"]
    effects = cs.directional_overlap(genes, diff.drop(columns="q"), top=5, cutoff=None)
    assert effects.direction.tolist()[-2:] == ["unchanged", "up"]
    with pytest.raises(cs.DataError, match="one sex"):
        cs.directional_overlap(genes, diff.assign(sex=list("fffmm")), top=5)
    with pytest.raises(cs.DataError, match="unique"):
        cs.directional_overlap(genes, pd.concat([diff, diff]), top=5)
    with pytest.raises(cs.DataError, match="Only"):
        cs.directional_overlap(genes, diff, top=7)
    with pytest.raises(cs.DataError, match="Tie at the top-2"):
        cs.directional_overlap(genes.clip(upper=6), diff, top=2)


def test_annotation_panel():
    var = pd.DataFrame(
        {"type": ["coding", "other", "coding", None]}, index=["lncABC", "nan", "x", "y"]
    )
    opts = {"genes.annotation": "type", "genes.types": ["coding"], "genes.version": "v1"}
    config = cs.load_config(overrides=opts)
    assert select_genes(var.index, config.genes, var=var) == ["lncABC", "x"]
    with pytest.raises(cs.DataError, match="annotation types"):
        select_genes(var.index, config.genes, var=var.assign(type="foo"))
    with pytest.raises(cs.ConfigError, match="version"):
        config.with_overrides({"genes.version": None})
    with pytest.raises(cs.ConfigError, match="include"):
        config.with_overrides({"genes.include": ["foo"]})
    shuffle = cs.load_config(overrides={"genes.shuffle": True, "genes.shuffle_seed": 14}).genes
    assert select_genes(var.index, shuffle, seed=1) == select_genes(var.index, shuffle, seed=2)


def test_bad_annotation_stops_the_queue_before_any_fit(tmp_path):
    study = cs.prepare(cs.datasets.synthetic(), age="age", sample="animal", units="months")
    models = {
        "ridge": {},
        "coding": {
            "model.name": "ridge",
            "genes.annotation": "absent",
            "genes.types": ["coding"],
            "genes.version": "v1",
        },
    }
    with pytest.raises(cs.DataError, match="annotations"):
        cs.plan(study, models=models, task="regression", output=tmp_path)
    assert not any(tmp_path.iterdir())


def test_grouped_feature_audit(tmp_path):
    cells = cs.datasets.synthetic()
    cells.var["type"] = ["coding"] * 12 + ["RNA"] * 35 + [None]
    study = cs.prepare(cells, age="age", sample="animal", units="months", layer="X")
    result = cs.benchmark(
        study,
        models={
            "coding": {
                "model.name": "ridge",
                "genes.version": "v1",
                "genes.annotation": "type",
                "genes.types": ["coding"],
            },
            "selected": {
                "model.name": "ridge",
                "genes.version": "v2",
                "genes.include": ["gene-3", "missing", "gene-1"],
            },
        },
        ensemble=False,
        folds=3,
        task="regression",
        output=tmp_path,
        device="cpu",
    )
    assert len(result.predictions) == cells.n_obs
    audits = [json.loads(p.read_text()) for p in tmp_path.rglob("gene-panel.json")]
    assert len(audits) == 6
    for panel in audits:
        if panel["version"] == "v1":
            assert len(panel["retained"]) == 12
            assert panel["unannotated"] == ["gene-47"]
        else:
            assert panel["unmatched"] == ["missing"]
            assert panel["retained"] == ["gene-1", "gene-3"]


def test_gene_set_import(tmp_path):
    path = tmp_path / "terms.gmt"
    path.write_text("neurons\texample\tx\tnan\n", encoding="utf8")
    assert cs.read_gmt(path) == {"neurons": {"x", "nan"}}
    path.write_text("term\turl\tx\nterm\turl\ty", encoding="utf8")
    with pytest.raises(cs.DataError, match="line 2"):
        cs.read_gmt(path)
