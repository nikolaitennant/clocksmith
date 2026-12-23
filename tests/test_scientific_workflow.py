"""End-to-end checks for the strict split, input diagnostics, DE and queue."""

import json
import logging

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import sparse

import clocksmith
from clocksmith.cli import main
from clocksmith.data.holdout import held_out_mask
from clocksmith.data.prepare import filter_cells, training_rows
from tests.conftest import make_adata


def fixture_cells():
    a = make_adata(120)
    a.obs["library"] = np.repeat(list("abcdef"), 20)
    a.obs["condition"] = np.repeat(["case", "reference"], 60)
    return a


def named(project):
    return project.with_overrides(
        {
            "holdout.group_by": "library",
            "holdout.test_groups": ["a"],
            "holdout.validation_groups": ["b"],
            "model.name": "logistic",
        }
    )


def test_whole_samples_in_all_three_partitions_and_no_stale_split(project):
    cells = fixture_cells()
    cfg = named(project)
    cells.write_h5ad(cfg.data.file)
    test = held_out_mask(cfg, cells)
    pool = filter_cells(cells, cfg, "train", test)
    fit, val = training_rows(pool, cfg)
    assert set(pool[fit].obs.library) == set("cdef")
    assert set(pool[val].obs.library) == {"b"}
    assert set(cells[test].obs.library) == {"a"}
    run = clocksmith.train(cfg)
    record = json.loads((run.run_dir / "run.json").read_text())
    assert record["n_train_cells"] == 80
    assert record["n_validation_cells"] == 20
    assert record["batch_corrected"] is False
    with pytest.raises(clocksmith.DataError, match="explicit fold"):
        held_out_mask(project, cells)
    cells.obs.iloc[0, cells.obs.columns.get_loc("library")] = "c"
    with pytest.raises(clocksmith.DataError, match="membership"):
        held_out_mask(cfg, cells)


def test_invalid_folds_do_not_train(project):
    with pytest.raises(clocksmith.ConfigError, match="disjoint"):
        named(project).with_overrides({"holdout.validation_groups": ["a"]})
    with pytest.raises(clocksmith.DataError, match="Unknown"):
        held_out_mask(
            named(project).with_overrides({"holdout.test_groups": ["nope"]}), fixture_cells()
        )


@pytest.mark.parametrize("matrix", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_duplicate_profiles_and_qc_are_non_destructive(matrix):
    cells = fixture_cells()
    x = cells.X.toarray()
    x[1] = x[0]
    x[2] = 0
    cells.X = matrix(x)
    report = clocksmith.check(cells)
    assert report.duplicate_profiles == 1
    assert clocksmith.check(cells, profiles=False).duplicate_profiles is None
    with pytest.raises(clocksmith.DataError, match="repeated nonempty"):
        report.raise_for_warnings()
    cleaned, audit = clocksmith.qc_cells(cells)
    assert cleaned.n_obs == 119
    assert cells.n_obs == 120
    assert not audit.keep.iloc[2]
    assert audit.keep.iloc[1]
    assert cleaned.obs_names.equals(cells.obs_names[audit.keep])


@pytest.mark.parametrize("axis", ["obs_names", "var_names"])
def test_duplicate_ids_block_split(project, axis):
    cells = fixture_cells()
    names = list(getattr(cells, axis))
    names[0] = names[1]
    setattr(cells, axis, names)
    assert any("duplicate" in warning for warning in clocksmith.check(cells).warnings)
    with pytest.raises(clocksmith.DataError, match="duplicate"):
        clocksmith.create_holdout(project, cells)


def test_preflight_report_and_queue_preview(project, tmp_path):
    cells = fixture_cells()
    cells.X = cells.X.astype(float)
    cells.X.data[0] = 0.25
    cells.write_h5ad(project.data.file)
    target = tmp_path / "preflight.json"
    assert main(["check", str(project.data.file), "--strict", "--json", str(target)]) == 1
    assert "non-integer" in str(json.loads(target.read_text())["warnings"])
    spec = tmp_path / "queue.yaml"
    spec.write_text(
        yaml.safe_dump(
            {"data": str(project.data.file), "runs": {"quick": {"model.name": "logistic"}}}
        )
    )
    assert clocksmith.queue(spec, dry_run=True).loc["quick", "status"] == "pending"
    assert main(["queue", str(spec), "--dry-run"]) == 0
    assert not list(tmp_path.rglob("split.json"))


def test_de_replicates_are_samples_and_missing_replication_is_explicit(caplog):
    caplog.set_level(logging.WARNING)
    cells = fixture_cells()
    kwargs = {"by": "condition", "reference": "reference"}
    table = clocksmith.differential_expression(cells, sample="library", **kwargs)
    assert table.samples.eq(3).all()
    assert table.reference_samples.eq(3).all()
    assert table.q.dropna().between(0, 1).all()
    assert table.q.notna().any()
    single = cells[cells.obs.library.isin(["a", "f"])].copy()
    effects = clocksmith.differential_expression(single, sample="library", **kwargs)
    assert effects.q.isna().all()
    assert effects.p.isna().all()
    assert "Only one sample" in caplog.text
    with pytest.raises(clocksmith.DataError, match="Give sample"):
        clocksmith.differential_expression(cells, **kwargs)
    old = clocksmith.differential_expression(cells, cell_level=True, **kwargs)
    assert old.method.eq("cell_wilcoxon_descriptive").all()
    assert "Cell-level Wilcoxon" in caplog.text
    cells.obs["library"] = "one"
    with pytest.raises(clocksmith.DataError, match="one 'condition'"):
        clocksmith.differential_expression(cells, sample="library", **kwargs)


def test_overlap_on_shared_gene_universe(tmp_path):
    a = pd.Series([9.0, 4.0, 3.0, 2.0, 1.0], index=list("xabcd"))
    b = pd.Series([9.0, 4.0, 3.0, 2.0, 1.0], index=list("yacbd"))
    a.to_frame("importance").to_csv(tmp_path / "gene_importance.csv")
    pairs = clocksmith.compare_rankings({"one": tmp_path, "two": b, "three": a}, top=2)
    assert len(pairs) == 3
    row = pairs.iloc[0]
    assert row.universe == 4
    assert row.overlap == 1
    assert row.expected == 1
    assert row.spearman == pytest.approx(0.8)
    assert row.fisher_p == pytest.approx(5 / 6)
    assert row.shared == ["a"]
    with pytest.raises(clocksmith.DataError, match="common"):
        clocksmith.compare_rankings({"a": a, "b": b}, top=5)
    with pytest.raises(clocksmith.DataError, match="universe"):
        clocksmith.gene_overlap({"a"}, {"c"}, universe={"a", "b"})


def test_literal_gene_names_are_distinct_from_missing_scores(tmp_path):
    path = tmp_path / "genes.csv"
    path.write_text("gene,a,b\nnan,3,5\nNA,4,4\n001,1,2\nna,1,0\n")
    scores = clocksmith.gene_importance(path)
    assert list(scores.index) == ["NA", "nan", "001", "na"]
    assert scores["nan"] == 4
    assert clocksmith.compare_rankings({"a": path, "b": scores}, top=2).iloc[0].shared == [
        "NA",
        "nan",
    ]
    for row in ["nan,2,", "a,NaN,1", "a,inf,1", ",1,2", "a,1,2\na,1,2"]:
        path.write_text("gene,a,b\n" + row)
        with pytest.raises(clocksmith.DataError):
            clocksmith.gene_importance(path)


@pytest.mark.parametrize(
    "table",
    [
        "gene,score\nx,a,1\ny,b,2\n",
        "gene,score\na,1\nx,b,2\n",
        "gene,score,score\na,10,1\nb,3,9\n",
        "gene,gene\na,1\n",
        "gene,score\na,1\na ,2\n",
    ],
)
def test_ranking_rejects_ambiguous_csv(tmp_path, table):
    path = tmp_path / "genes.csv"
    path.write_text(table)
    with pytest.raises(clocksmith.DataError):
        clocksmith.gene_importance(path)


def test_ranking_checks_in_memory_columns_and_ids():
    with pytest.raises(clocksmith.DataError, match="columns"):
        clocksmith.gene_importance(pd.DataFrame([[1, 2]], columns=["a", "a"]))
    with pytest.raises(clocksmith.DataError, match="whitespace"):
        clocksmith.gene_importance(pd.Series([1, 2], index=["abc", "abc "]))


def test_resume_compares_expression_in_memory_and_on_disk(project):
    config = project.with_overrides({"model.name": "logistic"})
    cells = fixture_cells()
    for memory in (False, True):
        data = cells if memory else None
        if not memory:
            cells.write_h5ad(config.data.file)
        first = clocksmith.train(data, config=config, skip_existing=True)
        same = clocksmith.train(data, config=config, skip_existing=True)
        assert first.run_dir == same.run_dir
        cells.X.data[0] += 1
        if not memory:
            cells.write_h5ad(config.data.file)
        updated = clocksmith.train(data, config=config, skip_existing=True)
        assert first.run_dir != updated.run_dir
