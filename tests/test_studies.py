"""Checks for the public, group-preserving study workflow."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import sparse
from scipy.io import mmwrite
from sklearn.linear_model import LogisticRegression

import clocksmith as cs
from clocksmith.cli import main
from clocksmith.data.prepare import Preprocessor
from clocksmith.studies.combine import score


@pytest.fixture
def cells() -> ad.AnnData:
    age = np.repeat([2, 10, 20], 24)
    ids = np.repeat([f"s{i}" for i in range(12)], 6)
    obs = pd.DataFrame(
        {
            "age": age,
            "animal": ids,
            "cell_type": ["a", "b"] * 36,
            "batch": ["X", "Y"] * 36,
            "sex": np.repeat(["F", "M"] * 6, 6),
        },
        index=[f"r{i}" for i in range(72)],
    )
    x = np.random.default_rng(42).poisson(2, (len(obs), 24)).astype(np.float32)
    for i, a in enumerate([2, 10, 20]):
        x[age == a, i * 5 : i * 5 + 5] += 5
    return ad.AnnData(
        sparse.csr_matrix(x),
        obs=obs,
        var=pd.DataFrame(index=["MT-A", *[f"g{i}" for i in range(23)]]),
    )


def test_qc_keeps_decisions_and_source(cells, tmp_path):
    assert cs.inspect_data(cells)["matrices"] == ["X"]
    assert cs.inspect_data(cells)["layers"] == []
    cells.layers["counts"] = cells.X.copy()
    assert cs.inspect_data(cells)["matrices"] == ["X", "counts"]
    assert cs.inspect_data(cells)["layers"] == ["counts"]
    cells.X = cells.X / 3
    assert cs.inspect_data(cells)["suggestions"]["sample"] == ["animal"]
    with pytest.raises(cs.DataError, match="Multiple"):
        cs.prepare(cells)
    with pytest.raises(cs.DataError, match="Fractional"):
        cs.prepare(cells, layer="X")
    study = cs.prepare(cells, layer="counts", qc={"min_counts": 68}, mito_prefix="MT-")
    assert len(study.cells) < len(cells)
    assert study.report(tmp_path)["excluded"] > 0
    assert (tmp_path / "review.html").exists()
    assert study.audit.loc[~study.audit.keep, "reason"].eq("min_counts").all()
    assert "mito_percent" in study.audit
    assert study.check.n_samples == study.cells.obs.animal.nunique()
    assert cells.n_obs == 72
    with pytest.raises(cs.DataError, match="exclude all"):
        cs.prepare(cells, layer="counts", qc={"min_counts": 500})
    with pytest.raises(cs.DataError, match="matched"):
        cs.prepare(cells, layer="counts", mito_prefix="mitochondria_")


@pytest.mark.parametrize(("role", "column"), [("age", "age"), ("sample", "animal")])
def test_case_variants_require_an_explicit_choice(cells, role, column):
    cells.obs[column.upper()] = 0
    assert cs.inspect_data(cells)["suggestions"][role] == [column, column.upper()]
    with pytest.raises(cs.DataError, match=f"Several possible {role} columns"):
        cs.prepare(cells)
    cells.obs[column.upper()] = cells.obs[column]
    study = cs.prepare(cells, age="age", sample="animal")
    assert study.check.n_samples == 12


def test_id_and_role_failures(cells, tmp_path):
    cells.obs["library"] = cells.obs.animal
    with pytest.raises(cs.DataError, match="Several"):
        cs.prepare(cells)
    with pytest.raises(cs.DataError, match="target"):
        cs.prepare(cells, sample="age")
    cells.obs_names = ["x"] * len(cells)
    with pytest.raises(cs.DataError, match="unique"):
        cs.prepare(cells, sample="animal")


def test_tables_preserve_labels(cells, tmp_path):
    counts = tmp_path / "counts.csv"
    info = tmp_path / "meta.tsv"
    cells.to_df().T.to_csv(counts)
    cells.obs.iloc[::-1].to_csv(info, sep="\t")
    study = cs.prepare(counts, metadata=info, genes_in_rows=True)
    assert study.cells.obs_names.equals(cells.obs_names)
    assert study.cells.var_names.equals(cells.var_names)
    assert list(study.cells.obs.animal) == list(cells.obs.animal)
    with pytest.raises(cs.DataError, match="exactly one"):
        cs.prepare(counts, metadata=cells.obs.iloc[:-1], genes_in_rows=True)
    counts.write_text("id,a,a\n1,2,3\n")
    with pytest.raises(cs.DataError, match="distinct"):
        cs.read_data(counts)


@pytest.mark.parametrize(("suffix", "sep"), [("csv", ","), ("tsv.gz", "\t")])
def test_sample_labels_survive_metadata_import(tmp_path, suffix, sep):
    path = tmp_path / f"metadata.{suffix}"
    x = tmp_path / "counts.csv"
    x.write_text("cell,a,b\n01,1,3\n02,2,4\n03,3,5\n04,4,6\n")
    donors = ["01", "1", "02", "2"]
    meta = pd.DataFrame({"mouse": donors, "age": [5, 5, 10, 10]}, index=["01", "02", "03", "04"])
    meta.iloc[::-1].to_csv(path, sep=sep)
    study = cs.prepare(x, metadata=path, age="age", sample="mouse", preprocessing="raw")
    assert study.check.n_samples == 4
    assert study.cells.obs.mouse.tolist() == donors
    assert pd.to_numeric(study.cells.obs.age).tolist() == [5, 5, 10, 10]


def test_extra_field_cannot_reassign_cells(tmp_path):
    x = tmp_path / "counts.csv"
    x.write_text("id,g,h\na,1,2\nb,3,4\n")
    info = tmp_path / "metadata.csv"
    info.write_text("id,donor,age\nb,a,A,5\na,b,B,10\n")
    with pytest.raises(cs.DataError, match="fields"):
        cs.read_data(x, metadata=info)


def test_duplicate_id_header_cannot_rename_a_gene(tmp_path):
    x = tmp_path / "counts.csv"
    x.write_text("id,id,b\na,1,2\nb,3,4\n")
    with pytest.raises(cs.DataError, match="distinct"):
        cs.read_data(x)


def test_matrix_market(cells, tmp_path):
    mmwrite(tmp_path / "matrix.mtx", cells.X.T)
    (tmp_path / "features.tsv").write_text(
        "\n".join(f"id{i}\t{g}\tGene Expression" for i, g in enumerate(cells.var_names))
    )
    (tmp_path / "barcodes.tsv").write_text("\n".join(cells.obs_names))
    study = cs.prepare(tmp_path, metadata=cells.obs)
    np.testing.assert_array_equal(study.cells.X.toarray(), cells.X.toarray())
    assert cs.read_data(tmp_path, gene_ids=True).var_names[0] == "id0"


def test_preprocessing_scale_and_reload(cells, tmp_path):
    study = cs.prepare(cells)
    config = cs.Config().with_overrides(study.settings)
    names = cells.var_names[:5].tolist()
    prep = Preprocessor.fit(cells, config, names)
    transformed = prep.features(cells).toarray()
    prep.save(tmp_path / "prep.json")
    restored = Preprocessor.load(tmp_path / "prep.json")
    x = cells.copy()
    x.X = x.X.toarray() * 3
    np.testing.assert_allclose(transformed, restored.features(x[:, ::-1]), rtol=1e-5)
    np.testing.assert_allclose(np.expm1(transformed).sum(axis=1), 1e4, rtol=1e-5)
    assert cs.prepare(cells, preprocessing="raw").settings["target_sum"] is None
    assert cs.load_config(preset="timeflies").target_sum is None


def test_pooled_methods_distinguish_filtering_from_group_size(cells, tmp_path):
    del cells.obs["batch"]
    cells.X.data[: cells.X.indptr[1]] = 0
    cells.X.eliminate_zeros()
    cells.obs.loc["r6", "cell_type"] = "rare"
    study = cs.prepare(cells, qc={"min_counts": 1}).bulk(by_cell_type=True, min_cells=2)
    study.benchmark(models=["ridge"], task="regression", folds=3, device="cpu", output=tmp_path)
    audit = pd.read_csv(tmp_path / "bulk-inclusion.csv", index_col="observation")
    assert audit.loc["r0", "reason"] == "min_counts"
    assert audit.loc["r6", "reason"] == "bulk_min_cells"
    assert audit.keep.sum() == 70
    text = (tmp_path / "methods.md").read_text(encoding="utf8")
    assert "`min_counts=1`" in text
    assert "retained 71 of 72 cells" in text
    assert "`animal` and `cell_type`" in text
    assert "minimum group size was 2" in text
    assert "70 cells contributed to 24 pooled profiles" in text


def test_pseudobulk(cells):
    study = cs.prepare(cells)
    with pytest.raises(cs.DataError, match="vary"):
        study.bulk()
    del cells.obs["batch"]
    study = cs.prepare(cells)
    grouped = study.bulk(by_cell_type=True, min_cells=2)
    assert grouped.cells.n_obs == 24
    assert grouped.cells.obs.n_cells.sum() == len(cells)
    assert grouped.cells.X.sum() == cells.X.sum()
    assert grouped.check.n_samples == 12
    assert study.bulk().cells.n_obs == 12
    with pytest.raises(cs.DataError, match="minimum"):
        study.bulk(min_cells=100)


def test_plan_locks_cohort_and_classes(cells, tmp_path):
    study = cs.prepare(cells)
    plan = cs.plan(study, models=["cnn", "ridge"], seeds=5, folds=4, output=tmp_path / "preview")
    assert plan.preview()["fits"] == 40
    assert not plan.output.exists()
    assert sorted(x for f in plan.folds for x in f.test) == sorted(cells.obs.animal.unique())
    for f in plan.folds:
        assert not set(f.train) & (set(f.validation) | set(f.test))
        assert not set(f.test) & set(f.validation)
    with pytest.raises(cs.DataError, match="exactly once"):
        cs.plan(study, folds=[["a"], ["b"], ["c"]])
    with pytest.raises(cs.ConfigError, match="override"):
        cs.plan(study, settings={"data.target": "sex"})
    with pytest.raises(cs.ConfigError, match="objective"):
        cs.plan(study, task="regression", objective="accuracy")
    with pytest.raises(cs.ConfigError, match="weight"):
        cs.plan(study, ensemble={"ridge": 1})
    with pytest.raises(cs.DataError, match="three independent"):
        cs.plan(cs.prepare(cells[12:].copy()))
    cells.obs.loc["r0", "age"] = 10
    with pytest.raises(cs.DataError, match="One age"):
        cs.plan(cs.prepare(cells))


def test_held_out_ages_do_not_change_ridge_predictions(cells, tmp_path):
    # Fix the groups before changing any labels. Each fold contains all three ages.
    groups = [[f"s{i}" for i in range(start, 12, 4)] for start in range(4)]
    changed = cells.obs.animal.isin(groups[0])

    def run(data, name):
        study = cs.prepare(data, sample="animal", age="age")
        plan = cs.plan(
            study, models=["ridge"], task="regression", folds=groups, output=tmp_path / name
        )
        return cs.run_plan(plan).predictions.predicted

    before = run(cells, "original")
    cells.obs.loc[changed, "age"] += 100
    after = run(cells, "changed")
    np.testing.assert_array_equal(before[changed], after[changed])
    # The same animals are training data in other rotations, where the change must matter.
    assert (before[~changed] - after[~changed]).abs().max() > 1


def test_transfer_checks_expression_on_clock_genes_only(cells, tmp_path):
    study = cs.prepare(cells, sample="animal", age="age")
    clock = study.benchmark(models=["ridge"], folds=3, output=tmp_path).best()
    query = cells[:3, :3].copy()
    query.var_names = ["MT-A", "g0", "other"]
    query.X = sparse.csr_matrix([[0, 1, 2], [0, 0, 3], [0, 0, 0]])
    info = clock.check_compatibility(query, important="g1")
    assert info["missing_important"] == ["g1"]
    assert info["zero_profiles"] == 1
    assert info["zero_model_profiles"] == 2
    assert any("no expression" in w for w in info["warnings"])
    with pytest.raises(cs.DataError, match="no expression"):
        clock.apply(query[1:], missing_genes="zero")
    query.X = query.X.toarray()
    assert clock.check_compatibility(query)["zero_model_profiles"] == 2
    with pytest.raises(cs.DataError, match="no expression"):
        clock.apply(query[1:], missing_genes="zero")


def test_classification_queue_and_transfer(cells, tmp_path):
    study = cs.prepare(cells, units="days")
    models = ["ridge", "ordinal"]
    out = tmp_path / "queue"
    p = cs.plan(
        study,
        models=models,
        folds=3,
        seeds=[4, 8],
        output=out,
        permutations=5,
        details={"species": "fly"},
    )
    result = cs.run_plan(p)
    assert result.predictions.index.equals(cells.obs_names)
    assert set(result.leaderboard().index) == {*models, "ensemble"}
    assert len(result.validation) == 9
    assert (out / "index.html").exists()
    assert "data:image/png" in (out / "index.html").read_text("utf8")
    assert len(list(out.rglob("run.json"))) == 12
    assert not list(out.rglob("metrics.json"))
    for f in p.folds:
        w = result.validation[result.validation.fold == f.number].sort_values(
            "unit_accuracy", ascending=False, kind="stable"
        )
        assert w.iloc[0].model == result.choices.loc[f.number - 1, "selected"]
    clock = result.best()
    assert clock.describe()["fits"] in {6, 12}
    with pytest.raises(cs.DataError, match="overlap"):
        clock.validate(cells)
    external = cells[:, 1:].copy()
    external.obs["animal"] = "external_" + external.obs.animal
    info = clock.check_compatibility(external, important=["MT-A"], details={"species": "mouse"})
    assert info["missing_important"] == ["MT-A"]
    assert info["mismatches"] == {"species": ["fly", "mouse"]}
    with pytest.raises(cs.DataError, match="missing genes"):
        clock.apply(external)
    scored = clock.validate(external, missing_genes="zero")
    assert "unit_mae" in scored.scores()
    assert scored.publication_report(tmp_path / "report").exists()
    assert len(pd.read_csv(out / "permutations.csv")) == 6
    cells.obs["note"] = "changed"
    with pytest.raises(cs.DataError, match="changed"):
        cs.benchmark(cs.prepare(cells), models=models, folds=3, output=out)


def test_age_ranges_use_only_the_training_donors_and_never_clip(cells, tmp_path):
    cells.obs["age"] = np.repeat([1, 2, 3, 4, 3, 6, 7, 8, 9, 10, 11, 12], 6)
    result = cs.benchmark(
        cs.prepare(cells, sample="animal", units="days"),
        models="ridge",
        task="regression",
        seeds=[42],
        folds=[[f"s{i}" for i in range(j, j + 4)] for j in (0, 4, 8)],
        output=tmp_path,
    )
    # Fold one trains on ages 9 to 12. Age 8 is only seen in validation.
    pred = result.predictions
    pred["predicted"] = 10.0
    for sample, value in [("s0", 8.0), ("s1", 12.0), ("s2", 9.0), ("s3", 400.0)]:
        pred.loc[pred.animal == sample, "predicted"] = value
    pred.loc[pred.animal.isin(["s5", "s6", "s7"]), "predicted"] = 3.0
    pred.loc[pred.animal == "s4", "predicted"] = [0.0, 6.0] * 3
    original = result.scores()
    result.report()
    out = pd.read_csv(tmp_path / "samples.csv", index_col=0)
    assert out.loc["s0", "training_min"] == 9
    assert out.loc["s0", "training_max"] == 12
    assert out.loc["s0", "observed_outside"]
    assert not out.loc["s4", "observed_outside"]
    assert set(out.index[out.estimate_outside]) == {"s0", "s3", "s8", "s9", "s10", "s11"}
    assert out.loc["s3", "estimate"] == 400
    assert result.scores() == original
    html = (tmp_path / "index.html").read_text("utf8")
    assert "6 of 12 sample estimates" in html
    assert "5 estimates were above the recorded age, 5 below and 2 equal" in html
    assert "mean signed error" in html


def test_yaml_and_resume(cells, tmp_path, capsys):
    del cells.obs["batch"]
    cells.write_h5ad(tmp_path / "mouse.h5ad")
    plan = tmp_path / "study.yaml"
    conf = {
        "data": "mouse.h5ad",
        "prepare": {"sample": "animal", "units": "months"},
        "bulk": {"min_cells": 3},
        "benchmark": {
            "task": "regression",
            "models": ["ridge", "elastic_net", "lasso"],
            "output": "result",
            "folds": 3,
        },
    }
    plan.write_text(yaml.safe_dump(conf))
    assert main(["catalog"]) == 0
    assert "PeterPan" in capsys.readouterr().out
    assert main(["inspect", str(tmp_path / "mouse.h5ad")]) == 0
    assert main(["study", str(plan), "--dry-run"]) == 0
    assert not (tmp_path / "result").exists()
    assert main(["study", str(plan)]) == 0
    dest = tmp_path / "result"
    assert len(pd.read_csv(dest / "samples.csv")) == 12
    assert (dest / "input-cells" / "inclusion.csv").is_file()
    gallery = cs.gallery(tmp_path).read_text("utf8")
    assert "result/index.html" in gallery
    assert "PeterPan" in gallery
    before = {run: run.stat().st_mtime_ns for run in dest.rglob("run.json")}
    second = cs.run_study(dest / "study.yaml")
    assert second.scores()["unit_mae"] >= 0
    assert len(before) == 9
    assert before == {run: run.stat().st_mtime_ns for run in dest.rglob("run.json")}
    assert second.best().predict(cells).shape[0] == 12
    assert main(["transfer", str(dest), str(tmp_path / "mouse.h5ad"), "--check"]) == 0


def test_sample_metrics_do_not_weight_large_animals_twice():
    frame = pd.DataFrame({"age": [0] * 9 + [1], "unit": ["a"] * 9 + ["b"], "predicted": [0] * 10})
    assert score(frame, "age", "unit") == {"mae": 0.1, "unit_mae": 0.5}


def test_cnn_and_custom_adapters(cells, tmp_path):
    from torch import nn

    def factory(*, seed):
        return LogisticRegression(random_state=seed, max_iter=500)

    def torch_model(*, n_genes, n_outputs, seed):
        return nn.Linear(n_genes, n_outputs)

    cs.register_model("tiny-linear-v1", factory)
    cs.register_model("tiny-net-v1", torch_model, kind="torch")
    assert cs.adapter("tiny-linear-v1")["model.name"] == "custom"
    with pytest.raises(cs.ConfigError, match="already"):
        cs.register_model("tiny-linear-v1", torch_model)
    with pytest.raises(cs.ConfigError, match="complexity"):
        cs.cnn_settings("huge")
    for size in ("small", "medium", "large", "timeflies"):
        c = cs.Config().with_overrides(cs.cnn_settings(size))
        if size == "timeflies":
            assert c.cnn == cs.load_config(preset="timeflies").cnn
    variants = {
        "tiny-linear-v1": {},
        "tiny-net-v1": {},
        "pocket": {"model.name": "cnn", **cs.cnn_settings(filters=[4, 8], dense=[12], dropout=0.2)},
    }
    result = cs.benchmark(
        cs.prepare(cells),
        models=variants,
        output=tmp_path,
        device="cpu",
        folds=3,
        settings={"training.epochs": 1},
    )
    for folder in tmp_path.rglob("run.json"):
        predictions = cs.load_clock(folder.parent).predict(cells)
        assert len(predictions) == len(cells)
    assert len(result.leaderboard()) == 4


def test_import_alignment_and_strict_units():
    t = pd.DataFrame(
        {
            "animal": ["a", "b"],
            "probability_2": [0.9, 0.1],
            "probability_10": [0.1, 0.9],
            "age": [2, 10],
        },
        index=["x", "y"],
    )
    kw = {
        "sample": "animal",
        "units": "days",
        "target": "age",
        "provenance": "test file",
        "classes": [2, 10],
    }
    a = cs.import_predictions(t, **kw)
    b = cs.import_predictions(t.iloc[::-1, ::-1], **{**kw, "classes": [10, 2]})
    combined = cs.ensemble([a, b])
    np.testing.assert_allclose(combined.predictions.expected_age, [2.8, 9.2])
    np.testing.assert_allclose(combined.predictions.disagreement, 0)
    assert combined.scores()["accuracy"] == 1
    with pytest.raises(cs.DataError, match="common target"):
        cs.ensemble([a, cs.import_predictions(t, **{**kw, "units": "months"})])
    with pytest.raises(cs.DataError, match="overlap"):
        cs.import_predictions(t, training_samples=["a"], **kw)
    with pytest.raises(cs.DataError, match="sum"):
        cs.import_predictions(t.assign(probability_2=0.5), **kw)
    with pytest.raises(cs.DataError, match="unique"):
        cs.import_predictions(pd.concat([t, t]), **kw)
    with pytest.raises(cs.DataError, match="observations"):
        cs.import_predictions(t, expected_ids=["y"], **kw)
    with pytest.raises(cs.DataError, match="labels"):
        cs.import_predictions(t, **{**kw, "classes": [2, 20]})
    with pytest.raises(cs.DataError, match="annotations"):
        cs.ensemble([a, cs.import_predictions(t.assign(age=[10, 2]), **kw)])


def test_composition_and_unmatched_strata(tmp_path):
    rows = []
    for group in ["control", "drug"]:
        for n in range(2):
            kinds = ["A"] * 9 + ["B"] if group == "control" else ["B"] * 9 + ["A"]
            rows.extend(
                {
                    "arm": group,
                    "animal": group + str(n),
                    "age": 5,
                    "type": kind,
                    "predicted": 10 if kind == "A" else 20,
                }
                for kind in kinds
            )
    result = cs.import_predictions(
        pd.DataFrame(rows),
        target="age",
        sample="animal",
        units="days",
        provenance="independent test",
    )
    effects = result.composition("arm", "control", cell_type="type", within=["age"])
    assert effects.loc[effects.analysis.eq("observed"), "difference"].item() == 8
    assert effects.loc[effects.analysis.eq("standardized"), "difference"].item() == pytest.approx(0)
    assert effects.loc[effects.analysis.eq("within_type"), "difference"].eq(0).all()
    result.predictions.loc[result.predictions.animal.eq("drug1"), "age"] = 9
    matched = result.compare("arm", "control", within=["age"])
    assert set(matched.status) == {"unmatched", "descriptive"}
    assert matched.ci_low.isna().all()
    assert result.publication_report(tmp_path).exists()


def test_calibration_exclusions():
    t = pd.DataFrame(
        {
            "age": [2, 2, 4, 4, 8, 8],
            "animal": list("abcdef"),
            "date": [1, 1, 2, 2, 3, 3],
            "predicted": [2, 2, 4, 4, 8, 8],
        }
    )
    result = cs.import_predictions(
        t, target="age", sample="animal", units="days", provenance="controls"
    )
    review = result.calibration(t.age.gt(0))
    assert review.status.eq("supported").all()
    assert review.absolute_error.eq(0).all()
    dated = result.calibration(t.age.gt(0), group="date")
    assert dated.calibrated.isna().sum() == 4
    assert len(dated) == 6
    with pytest.raises(cs.DataError, match="index"):
        result.calibration(t.age.gt(0).iloc[::-1])


def test_gene_sets():
    t = cs.enrich({"a", "b"}, {"one": {"a", "b", "d"}, "two": {"c"}}, universe={"a", "b", "c"})
    assert list(t.overlap) == [2, 0]
    assert t.unmeasured.sum() == 1
    assert (t.q_value >= t.fisher_p).all()


def test_train_by_documents_missing_replication(cells, tmp_path):
    cells.obs.loc["r1", "cell_type"] = "rare"
    groups = cs.train_by(
        cs.prepare(cells), group="cell_type", models=["ridge"], folds=3, output=tmp_path
    )
    assert set(groups) == {"a", "b"}
    assert "skipped" in pd.read_csv(tmp_path / "groups.csv").status.tolist()


def test_study_notebook_and_example_plan(tmp_path, monkeypatch):
    examples = Path(__file__).resolve().parents[1] / "examples"
    doc = json.loads((examples / "build-a-clock.ipynb").read_text("utf8"))
    monkeypatch.chdir(tmp_path)
    namespace = {}
    for cell in doc["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
    preview = cs.read_plan(examples / "study.yaml", data=tmp_path / "clocksmith-demo/training.h5ad")
    assert preview.preview()["fits"] == 12
    assert (tmp_path / "clocksmith-demo/transfer/index.html").exists()


def test_review_too_few_samples_and_partial_aggregates(tmp_path, cells):
    del cells.obs["batch"]
    cells.obs.loc["r0", "cell_type"] = "rare"
    grouped = cs.prepare(cells).bulk(by_cell_type=True, min_cells=2)
    assert not grouped.aggregation_audit.loc["r0", "keep"]
    assert grouped.aggregation_audit.loc["r0", "reason"] == "bulk_min_cells"
    cells[:12].copy().write_h5ad(tmp_path / "tiny.h5ad")
    conf = tmp_path / "tiny.yaml"
    conf.write_text("data: tiny.h5ad\nbenchmark:\n  output: audit\n")
    assert main(["study", str(conf), "--review"]) == 0
    assert (tmp_path / "audit/review.html").exists()
    assert main(["study", str(conf), "--dry-run"]) == 1
    assert not (tmp_path / "audit/runs").exists()


def test_raw_source_and_scvi_support(cells):
    cells.raw = cells.copy()
    cells.X = cells.X / 3
    study = cs.prepare(cells, layer="raw")
    assert not study.audit.fractional.any()
    cells.obs["batch"] = cells.obs.animal
    scvi = cs.prepare(cells, layer="raw", preprocessing="scvi", batch="batch")
    with pytest.raises(cs.DataError, match="every batch"):
        cs.plan(scvi)


def test_same_features_independent_of_outer_values(cells, tmp_path):
    study = cs.prepare(cells, highly_variable=10)
    first = cs.plan(study, models=["ridge"], folds=4, output=tmp_path / "first")
    test = first.folds[0].test
    train = first.folds[0].train
    perturbed = cells.copy()
    x = perturbed.X.toarray()
    x[cells.obs.animal.isin(test).to_numpy(), -3:] += 1000
    perturbed.X = sparse.csr_matrix(x)
    second = cs.plan(
        cs.prepare(perturbed, highly_variable=10),
        models=["ridge"],
        folds=4,
        output=tmp_path / "second",
    )
    assert second.folds[0].train == train
    preprocessors = []
    for queue in (first, second):
        cfg = queue.config(queue.folds[0], 42, "ridge")
        run = cs.train(queue.study.cells, config=cfg, evaluate_after=False)
        preprocessors.append(Preprocessor.load(run.run_dir / "preprocessor.json"))
    assert preprocessors[0].genes == preprocessors[1].genes
    assert preprocessors[0].target_sum == preprocessors[1].target_sum


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_pooling_keeps_whole_animals(cells, tmp_path, task):
    cells.obs = cells.obs[["age", "animal"]].copy()
    study = cs.prepare(cells, age="age", sample="animal", units="days", preprocessing="raw")
    kwargs = {
        "epochs": 3,
        "folds": 4,
        "genes": 12,
        "width": 8,
        "device": "cpu",
        "seeds": [42, 11],
        "max_cells": 5,
        "task": task,
    }
    result = cs.pooling_benchmark(study, **kwargs, output=tmp_path)
    assert result.scores.samples.tolist() == [12, 12, 12]
    assert result.scores.index.tolist() == ["pseudobulk", "mean", "attention"]
    assert len(result.selection) == 8
    for row in result.selection.itertuples():
        assert len(set(row.train + row.validation + row.test)) == 12
        assert not (set(row.train) & set(row.test))
        assert len(row.features) == 12
    for table in result.predictions.values():
        assert table.predictions.n_cells.eq(5).all()
        assert table.predictions.index.is_unique
    assert len(json.loads((tmp_path / "selection.json").read_text())["folds"]) == 8
    again = cs.pooling_benchmark(study, **kwargs)
    pd.testing.assert_frame_equal(again.scores, result.scores)
    with pytest.raises(cs.DataError, match="unaggregated"):
        cs.pooling_benchmark(study.bulk(), **kwargs)


def test_pooling_feature_selection_uses_only_training(cells):
    study = cs.prepare(cells, age="age", sample="animal", units="days", preprocessing="raw")
    options = {"epochs": 2, "folds": 4, "genes": 5, "width": 4, "device": "cpu"}
    first = cs.pooling_benchmark(study, **options)
    fold = first.selection.iloc[0]
    altered = cells.copy()
    x = altered.X.toarray()
    x[altered.obs.animal.isin(fold.test).to_numpy(), :12] *= 10000
    altered.X = sparse.csr_matrix(x)
    changed = cs.prepare(altered, age="age", sample="animal", units="days", preprocessing="raw")
    second = cs.pooling_benchmark(changed, **options)
    assert fold.features == second.selection.iloc[0].features
    assert fold.attention_epoch == second.selection.iloc[0].attention_epoch
