"""The unit here is a sample, never a cell, seed or gene."""

import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import clocksmith as cs


def cohort(name="a"):
    # Each row before repeating is a different animal. Depth per cell is 100.
    profiles = np.array(
        [
            [10, 50, 10, 0, 0, 30],
            [20, 40, 10, 0, 0, 30],
            [50, 10, 10, 0, 5, 25],
            [50, 10, 10, 0, 5, 25],
            [20, 30, 10, 0, 0, 40],
            [30, 20, 10, 0, 0, 40],
        ]
    )
    repeat = [1, 9, 2, 2, 4, 2]
    samples = np.repeat([f"{name}-{i}" for i in range(6)], repeat)
    obs = pd.DataFrame(
        {
            "age": np.repeat([2, 2, 10, 10, 20, 20], repeat),
            "donor": samples,
            "sex": "F",
            "batch": "A",
        },
        index=[f"cell{i}" for i in range(len(samples))],
    )
    var = pd.DataFrame(index=["nan", "down", "flat", "off", "mid", "reserve"])
    return ad.AnnData(sparse.csr_matrix(np.repeat(profiles, repeat, axis=0)), obs=obs, var=var)


def prepare(data, units="days", **options):
    return cs.prepare(data, sample="donor", age="age", units=units, preprocessing="raw", **options)


def trajectory(name="a"):
    return cs.age_trajectory(prepare(cohort(name)))


def test_means_are_per_sample_and_retain_reversals():
    result = trajectory()
    assert result.means.index.tolist() == [2, 10, 20]
    assert result.means.loc[2, "nan"] == pytest.approx(np.log2([100001, 200001]).mean())
    assert result.genes.loc["nan", "rho"] == pytest.approx(0.5)
    assert result.genes.loc["down", "rho"] == pytest.approx(-0.5)
    assert result.genes.loc["nan", "reversal"]
    assert not result.genes.loc["flat", "reversal"]
    assert result.genes.loc["flat", "rho"] == 0
    assert result.samples.loc["a-1", "cells"] == 9
    assert result.samples.loc["a-1", "depth"] == 900
    assert not result.genes.loc["off", "detected"]
    assert not result.genes.loc["mid", "endpoint_detected"]
    study = prepare(cohort())
    late = cs.age_trajectory(study, ages=[10, 20], subset={"sex": "F"})
    assert late.genes.loc["nan", "effect"] < 0
    assert not late.genes.loc["nan", "reversal"]
    assert late.means.shape == (2, 6)


def test_extra_libraries_cannot_reverse_an_age_contrast():
    # Three libraries from the high-expressing older animal would turn a
    # decrease into an increase if each library got an independent vote.
    obs = pd.DataFrame(
        {"age": [3, 3, 24, 24, 24, 24], "donor": list("abcccd")},
        index=list("ABCDEF"),
    )
    obs["library"] = obs.index
    counts = np.array([[64, 36], [128, 72], [100, 0], [200, 0], [300, 0], [25, 75]])
    cells = ad.AnnData(counts, obs=obs, var=pd.DataFrame(index=["gene", "other"]))
    study = cs.prepare(cells, sample="library", age="age", units="days", preprocessing="raw")
    with pytest.raises(cs.DataError, match="sample='donor'"):
        cs.age_trajectory(study)

    result = cs.age_trajectory(prepare(cells))
    expected = np.log2([1000001, 250001]).mean() - np.log2(640001)
    assert result.genes.loc["gene", "effect"] == pytest.approx(expected)
    assert len(result.samples) == 4


def test_only_retained_libraries_count_towards_subject_check():
    cells = cohort()
    cells.obs["library"] = cells.obs["donor"].copy()
    cells.obs.loc["cell1", "library"] = "extra"
    study = cs.prepare(cells, sample="library", age="age", units="days", preprocessing="raw")
    with pytest.raises(cs.DataError, match="donor"):
        cs.age_trajectory(study)
    filtered = cs.age_trajectory(study, min_cells=2)
    assert set(filtered.settings["excluded_samples"]) == {"a-0", "extra"}
    late = cs.age_trajectory(study, ages=[10, 20])
    assert len(late.samples) == 4


def test_repeated_visits_are_not_independent_subjects():
    cells = cohort()
    cells.obs["Mouse_ID"] = cells.obs["donor"].replace({"a-4": "a-0"})
    study = prepare(cells)
    with pytest.raises(cs.DataError, match="Mouse_ID"):
        cs.age_trajectory(study)
    assert len(cs.age_trajectory(study, ages=[10, 20]).samples) == 4


def test_mapping_keeps_original_depth_and_exact_ids():
    cells = cohort("b")
    cells.var["canonical"] = ["nan", "down", "flat", "other", "other", None]
    target = cs.age_trajectory(prepare(cells), gene_id="canonical")
    assert target.mapping.status.tolist() == ["unique"] * 3 + ["ambiguous"] * 2 + ["missing"]
    assert target.expression.iloc[0, 0] == pytest.approx(np.log2(100001))
    result = cs.replicate_genes(trajectory(), target, {"test": ["nan", "flat", "other", "absent"]})
    r = result.summary.iloc[0]
    assert r.agreement == 0.75
    assert r.agreement_points == 1.5
    assert r.measured == 2
    assert r.ties == 1
    assert not r.coverage_ok
    assert result.genes.target_status.tolist() == ["detected", "detected", "ambiguous", "absent"]
    assert result.genes.agreement.isna().sum() == 2
    assert any("inconclusive" in w for w in result.warnings)


def test_equal_points_can_have_different_measured_agreement(tmp_path):
    target = cohort("b")
    target.var_names = ["down", "nan", "flat", "off", "mid", "reserve"]
    result = cs.replicate_genes(
        trajectory(),
        cs.age_trajectory(prepare(target)),
        {"partial": ["reserve", "absent"], "complete": ["reserve", "down"]},
        output=tmp_path,
    )
    summary = result.summary.set_index("panel")
    assert summary.agreement_points.to_dict() == {"partial": 1, "complete": 1}
    assert summary.agreement.to_dict() == {"partial": 1, "complete": 0.5}
    assert summary.oppose.to_dict() == {"partial": 0, "complete": 1}
    page = (tmp_path / "index.html").read_text(encoding="utf8")
    assert page.count("1 of 2 points") == 2
    assert "100.0% among measured" in page
    assert "50.0% among measured" in page


def test_intermediate_expression_and_no_eligible_genes(tmp_path):
    target = cohort("b")
    target.var_names = ["mid", "down", "flat", "off", "nan", "reserve"]
    result = cs.replicate_genes(
        trajectory(),
        cs.age_trajectory(prepare(target)),
        {"silent": ["off", "nan"], "missing": ["NA"]},
        output=tmp_path,
    )
    assert result.summary.measured.tolist() == [0, 0]
    assert result.summary.agreement_points.tolist() == [0, 0]
    assert result.summary.agreement.isna().all()
    assert "No agreement estimate" in (tmp_path / "index.html").read_text(encoding="utf8")
    assert result.summary.series_measured.tolist() == [1, 0]
    assert result.omissions.empty
    assert result.genes.target_status.tolist() == ["zero", "intermediate_only", "absent"]


def test_omission_keeps_age_window_and_eligibility():
    src = trajectory()
    effects = src.leave_one_out(["nan"])
    assert len(effects) == 4
    assert effects.loc["a-0", "nan"] == pytest.approx(
        src.means.loc[20, "nan"] - src.expression.loc["a-1", "nan"]
    )
    sub = cs.age_trajectory(prepare(cohort("b")), min_cells=2)
    assert sub.settings["excluded_samples"] == ["b-0"]
    result = cs.replicate_genes(src, sub, {"clock": ["nan", "down"]})
    assert len(result.omissions) == 7
    assert result.omissions.set_index("sample").loc[["b-1"], "agreement"].isna().all()
    assert any("one sample" in msg for msg in result.warnings)


def test_panel_selection_rejects_signed_cancellation_and_arbitrary_cutoffs():
    source = trajectory()
    genes = ["down", "nan", "reserve", "flat"]
    signed = pd.DataFrame({"x": [10, 3, 2, 1], "y": [-10, 3, 2, 1]}, index=genes)
    with pytest.raises(cs.DataError, match="nonnegative"):
        cs.rank_gene_panels(source, {"clock": {"fit": signed}}, top=2)
    with pytest.raises(cs.DataError, match="nonnegative"):
        cs.ranking_sensitivity(
            {"a": signed, "b": signed.abs()},
            pd.DataFrame({"seed": [1, 2]}, index=["a", "b"]),
            top=2,
        )
    tied = pd.Series([1, 0, 0, 0], index=genes)
    with pytest.raises(cs.DataError, match="Tie at the top-2"):
        cs.rank_gene_panels(source, {"clock": {"fit": tied}}, top=2)
    fits = {"a": signed.x, "b": pd.Series([10, 2, 3, 1], index=genes)}
    with pytest.raises(cs.DataError, match="consensus"):
        cs.rank_gene_panels(source, {"clock": fits}, top=2)


def test_fixed_ranking_and_html(tmp_path):
    source = trajectory()
    method = {
        "A": pd.Series({"down": 3, "nan": 8, "reserve": 0.2, "flat": 2, "not_measured": 99}),
        "B": pd.Series({"down": 7, "nan": 6, "reserve": 0.5, "flat": 2}),
    }
    ranks = cs.rank_gene_panels(source, {"clock": method, "linear": {"s": method["A"]}}, top=2)
    assert ranks.panels["clock"] == ["down", "nan"]
    assert "not_measured" not in ranks.stability.gene.tolist()
    assert len(ranks.comparison) == 3
    assert ranks.stability.query("method=='clock' and selected").top_count.eq(2).all()
    assert ranks.stability.query("method=='clock'").fits.eq(2).all()
    # Losing a gene in the target never promotes a lower-ranked gene.
    target = cohort("b")
    target.var_names = ["renamed", *target.var_names[1:]]
    result = cs.replicate_genes(source, cs.age_trajectory(prepare(target)), ranks, output=tmp_path)
    assert result.summary.iloc[0].measured == 1
    assert (tmp_path / "stability.csv").is_file()
    assert (tmp_path / "comparison.csv").is_file()
    info = json.loads((tmp_path / "study.json").read_text(encoding="utf8"))
    assert info["panels"] == ranks.panels
    page = (tmp_path / "index.html").read_text(encoding="utf8")
    assert 'id="profiles"' in page
    assert "a-0" not in page
    assert "nan" in page
    assert "insufficient" in page


def test_html_escapes_gene_and_panel_labels(tmp_path):
    bad = "</script><script>alert(1)</script>"
    cells = cohort()
    cells.var_names = [bad, *cells.var_names[1:]]
    result = cs.replicate_genes(cs.age_trajectory(prepare(cells)), trajectory("b"), {bad: [bad]})
    page = result.report(tmp_path).read_text(encoding="utf8")
    assert bad not in page
    assert "<option>&lt;/script&gt;" in page


@pytest.mark.parametrize("genes", [[], ["nan", "nan"], [" "], "nan", [None]])
def test_bad_panels(genes):
    with pytest.raises(cs.DataError):
        cs.replicate_genes(trajectory(), trajectory("b"), {"bad": genes})


def test_require_comparable_metadata():
    source = trajectory()
    with pytest.raises(cs.DataError, match="separate"):
        cs.replicate_genes(source, source, {"a": ["nan"]})
    with pytest.raises(cs.DataError, match="units"):
        cs.replicate_genes(source, cs.age_trajectory(prepare(cohort("b"), "years")), {"a": ["nan"]})
    with pytest.raises(cs.DataError, match="entire age"):
        cs.age_trajectory(prepare(cohort()), min_cells=3)
    with pytest.raises(cs.DataError, match="absent"):
        cs.age_trajectory(prepare(cohort()), ages=[2, 30])
    cells = cohort()
    cells.obs.iloc[2, cells.obs.columns.get_loc("sex")] = "M"
    with pytest.raises(cs.DataError, match="Multiple"):
        cs.age_trajectory(prepare(cells), subset={"sex": "F"})
    with pytest.raises(cs.DataError, match="common"):
        cs.rank_gene_panels(source, {"model": {"x": pd.Series({"nan": 1})}}, top=2)


def test_sample_table_can_keep_its_id_column():
    single = cohort()[[0, 1, 10, 12, 14, 18]].copy()
    single.obs.index = pd.Index(single.obs.donor, name="donor")
    curve = cs.age_trajectory(prepare(single))
    assert len(curve.samples) == 6
    assert single.obs.index.name == "donor"


def test_markers_count_independent_samples():
    study = prepare(cohort(), expect_zero=[("sex", "F", "mid")])
    assert any("4 of 20 cells across 2 of 6 samples" in w for w in study.check.warnings)


def test_equal_cell_budget(tmp_path):
    cells = cs.datasets.synthetic()
    study = cs.prepare(cells, age="age", sample="animal", preprocessing="raw", units="months")
    with pytest.raises(cs.DataError, match="max_cells <= 24"):
        cs.pooling_benchmark(study, max_cells=25, equal_cells=True)
    result = cs.pooling_benchmark(
        study, folds=3, epochs=1, max_cells=7, equal_cells=True, device="cpu", output=tmp_path
    )
    assert all(set(entry.values()) == {7} for entry in result.selection.cells_per_sample)
    assert json.loads((tmp_path / "selection.json").read_text())["equal_cells"] is True
