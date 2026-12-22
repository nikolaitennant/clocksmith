import json
import logging

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from clocksmith.config import GeneConfig, load_config
from clocksmith.data import io
from clocksmith.data.genes import select_genes
from clocksmith.data.holdout import (
    cell_groups,
    create_holdout,
    held_out_mask,
    split_indices,
    stratification_labels,
    with_groups,
)
from clocksmith.data.prepare import Preprocessor, filter_cells, train_validation_split
from clocksmith.errors import DataError
from tests.conftest import make_adata

# ---------------------------------------------------------------- files


def test_a_missing_data_file_is_named(project):
    with pytest.raises(DataError, match="does not exist"):
        io.load(project.with_overrides({"data.file": "nowhere.h5ad"}))


def test_cells_in_memory_need_a_name_for_their_results(project):
    unnamed = project.with_overrides({"data.file": None})
    with pytest.raises(DataError, match=r"data\.name"):
        io.dataset_dir(unnamed)


def test_gene_lists_are_read_and_missing_files_named(project, tmp_path):
    both = project.with_overrides({"genes.remove_unaccounted": True})
    with pytest.raises(DataError, match=r"genes\.autosomal_genes"):
        io.read_gene_lists(both)
    (tmp_path / "autosomal.csv").write_text("a\nb\n")
    (tmp_path / "sex.csv").write_text("x \n")
    config = both.with_overrides(
        {
            "genes.autosomal_genes": str(tmp_path / "autosomal.csv"),
            "genes.sex_genes": str(tmp_path / "sex.csv"),
        }
    )
    lists = io.read_gene_lists(config)
    assert lists.autosomal == {"a", "b"}
    assert lists.sex == {"x"}


def test_dropping_sex_genes_needs_only_the_sex_list(project, tmp_path):
    (tmp_path / "sex.csv").write_text("x\n")
    config = project.with_overrides(
        {"genes.remove_sex": True, "genes.sex_genes": str(tmp_path / "sex.csv")}
    )

    lists = io.read_gene_lists(config)

    assert lists.sex == {"x"}
    assert lists.autosomal is None


# -------------------------------------------------------------- holdout


def held_out_of(config, cells=None):
    cells = io.load(config) if cells is None else cells
    return cells, held_out_mask(config, cells)


def test_holdout_is_stratified_and_recorded_by_name(project):
    path = create_holdout(project)
    cells, held_out = held_out_of(project)

    assert held_out.sum() == 100
    assert json.loads(path.read_text())["n_cells_in_dataset"] == cells.n_obs
    proportions = pd.concat(
        [
            cells.obs["age"].value_counts(normalize=True),
            cells[held_out].obs["age"].value_counts(normalize=True),
        ],
        axis=1,
    )
    assert (proportions.iloc[:, 0] - proportions.iloc[:, 1]).abs().max() < 0.02


def test_holdout_is_not_redrawn_unless_forced(project):
    path = create_holdout(project)
    first = json.loads(path.read_text())["held_out"]

    create_holdout(project.with_overrides({"seed": 1}))
    assert json.loads(path.read_text())["held_out"] == first

    create_holdout(project.with_overrides({"seed": 1}), force=True)
    assert json.loads(path.read_text())["held_out"] != first


def test_cell_names_must_be_unique_to_record_a_split(project, tmp_path):
    cells = make_adata()
    cells.obs_names = ["same"] * cells.n_obs
    with pytest.raises(DataError, match="unique"):
        create_holdout(project.with_overrides({"data.name": "dupes"}), cells)


def test_split_is_reproducible(adata):
    a = split_indices(adata.obs, 80, ("age",), seed=3)
    b = split_indices(adata.obs, 80, ("age",), seed=3)
    np.testing.assert_array_equal(a[1], b[1])


def test_split_size_must_leave_both_sides(adata):
    with pytest.raises(DataError, match="both sides"):
        split_indices(adata.obs, adata.n_obs, ("age",), seed=0)


def test_stratification_drops_columns_that_leave_singletons():
    obs = pd.DataFrame({"age": ["5"] * 4 + ["30"] * 4, "id": list("abcdefgh")})
    labels = stratification_labels(obs, ("age", "id"))
    assert set(labels) == {"5", "30"}


def test_stratification_names_missing_columns(adata):
    with pytest.raises(DataError, match="nope"):
        stratification_labels(adata.obs, ("age", "nope"))


# ------------------------------------------------------- grouped holdout

LIBRARY_AGES = ("5", "30", "50", "70")
NAME_PATTERN = "^[^_]+_(.+)$"


def library_obs(per_age: int = 5, cells: int = 20) -> pd.DataFrame:
    """Cells in equal-sized libraries, each library holding a single age."""
    rows = [
        (age, f"lib_{age}_{n}")
        for age in LIBRARY_AGES
        for n in range(per_age)
        for _ in range(cells)
    ]
    obs = pd.DataFrame(rows, columns=["age", "library"])
    obs.index = [f"ACGT{i}-1_{library}" for i, library in enumerate(obs["library"])]
    return obs


def held_out_libraries(obs: pd.DataFrame, n_eval: int, seed: int = 0) -> set[str]:
    _, held_out = split_indices(obs, n_eval, ("age",), seed=seed, groups=obs["library"])
    return set(obs["library"].iloc[held_out])


def test_grouped_split_keeps_every_library_on_one_side():
    obs = library_obs()
    train, held_out = split_indices(obs, 80, ("age",), seed=0, groups=obs["library"])

    assert set(obs["library"].iloc[train]).isdisjoint(obs["library"].iloc[held_out])
    assert len(train) + len(held_out) == len(obs)


def test_grouped_split_holds_out_each_age_in_proportion():
    obs = library_obs()
    _, held_out = split_indices(obs, 160, ("age",), seed=0, groups=obs["library"])

    # 160 of 400 cells is two of the five 20-cell libraries at each age.
    assert obs["age"].iloc[held_out].value_counts().to_dict() == dict.fromkeys(LIBRARY_AGES, 40)


@pytest.mark.parametrize("n_eval", [1, 159])
def test_grouped_split_leaves_a_library_of_each_age_on_both_sides(n_eval):
    obs = library_obs(per_age=2)
    train, held_out = split_indices(obs, n_eval, ("age",), seed=0, groups=obs["library"])

    assert set(obs["age"].iloc[train]) == set(obs["age"].iloc[held_out]) == set(LIBRARY_AGES)


def test_grouped_split_repeats_for_a_seed_and_varies_between_seeds():
    obs = library_obs()

    assert held_out_libraries(obs, 80, seed=0) == held_out_libraries(obs, 80, seed=0)
    assert len({frozenset(held_out_libraries(obs, 80, seed=seed)) for seed in range(5)}) > 1


def test_an_age_with_a_single_library_is_trained_on_and_not_scored(caplog):
    obs = library_obs()
    obs.loc[obs["age"] == "70", "library"] = "the_only_one"

    train, held_out = split_indices(obs, 80, ("age",), seed=0, groups=obs["library"])

    assert "the_only_one" in set(obs["library"].iloc[train])
    assert set(obs["age"].iloc[held_out]) == {"5", "30", "50"}
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("'70'" in message and "the_only_one" in message for message in warnings)


def test_a_grouped_split_with_nothing_to_hold_out_is_refused():
    obs = library_obs(per_age=1)

    with pytest.raises(DataError, match="No group can be held out"):
        split_indices(obs, 40, ("age",), seed=0, groups=obs["library"])


def test_a_library_alone_in_a_finer_stratum_stays_in_training(caplog):
    obs = library_obs()
    obs["sex"] = np.where(obs["library"].str[-1].astype(int) % 2 == 0, "female", "male")
    obs.loc[obs["library"] == "lib_5_4", "sex"] = "mix"

    train, held_out = split_indices(obs, 160, ("age", "sex"), seed=0, groups=obs["library"])

    assert "lib_5_4" in set(obs["library"].iloc[train])
    assert set(obs["age"].iloc[held_out]) == set(LIBRARY_AGES)
    assert "lib_5_4" in caplog.text


def test_groups_come_from_the_column_when_it_exists():
    obs = library_obs()
    assert list(cell_groups(obs, "library", None)) == list(obs["library"])


def test_groups_are_parsed_from_cell_names_when_the_column_is_missing():
    obs = library_obs()
    parsed = cell_groups(obs.drop(columns="library"), "library", NAME_PATTERN)
    assert list(parsed) == list(obs["library"])


def test_missing_group_column_points_at_group_pattern(adata):
    with pytest.raises(DataError, match=r"'library'.*holdout\.group_pattern"):
        cell_groups(adata.obs, "library", None)


def test_group_pattern_that_misses_a_cell_name_quotes_one(adata):
    with pytest.raises(DataError, match=r"400 cell names.*'cell_0'"):
        cell_groups(adata.obs, "library", "-1_(.+)$")


@pytest.mark.parametrize("pattern", [r"cell_\d+(.*)$", r"cell_\d+(?:_(.+))?$"])
def test_group_pattern_that_captures_nothing_is_not_a_group(adata, pattern):
    with pytest.raises(DataError, match=r"400 cell names.*'cell_0'"):
        cell_groups(adata.obs, "library", pattern)


def test_cells_without_a_group_are_refused():
    obs = library_obs()
    obs.loc[obs.index[:3], "library"] = None

    with pytest.raises(DataError, match=r"3 cells have no value in 'library'"):
        cell_groups(obs, "library", None)


def test_an_existing_group_column_is_used_as_it_is(project):
    cells = make_adata()
    cells.obs["animal"] = np.arange(cells.n_obs) % 40
    config = project.with_overrides({"holdout.group_by": "animal", "data.name": "animals"})

    grouped, held_out = held_out_of(config, with_groups(cells, config))

    assert grouped is cells
    assert set(cells.obs["animal"][held_out]).isdisjoint(cells.obs["animal"][~held_out])


def test_holdout_by_library_reads_the_library_from_cell_names(project):
    cells = make_adata()
    cells.obs_names = [f"ACGT{i}-1_lib_{age}_{i % 4}" for i, age in enumerate(cells.obs["age"])]
    config = project.with_overrides(
        {"holdout.group_by": "library", "holdout.group_pattern": NAME_PATTERN, "data.name": "libs"}
    )

    grouped, held_out = held_out_of(config, with_groups(cells, config))

    library = grouped.obs["library"]
    assert set(library[held_out]).isdisjoint(library[~held_out])
    assert set(grouped.obs["age"][held_out]) == set(grouped.obs["age"][~held_out])
    assert library.iloc[0] == grouped.obs_names[0].split("_", 1)[1]
    assert "library" not in cells.obs


# ---------------------------------------------------------------- genes

NAMES = pd.Index(["lnc_a", "auto_1", "auto_2", "auto_3", "sex_1", "lnc_sex", "other"])
LISTS = io.GeneLists(
    autosomal=frozenset({"auto_1", "auto_2", "auto_3", "lnc_a"}),
    sex=frozenset({"sex_1", "lnc_sex"}),
)


def test_no_filters_keeps_everything_in_order():
    assert select_genes(NAMES, GeneConfig()) == list(NAMES)


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({"remove_sex": True}, ["lnc_a", "auto_1", "auto_2", "auto_3", "other"]),
        ({"remove_autosomal": True}, ["sex_1", "lnc_sex", "other"]),
        ({"remove_unaccounted": True}, list(NAMES[:-1])),
        ({"only_lnc": True}, ["lnc_a", "lnc_sex"]),
        ({"remove_lnc": True}, ["auto_1", "auto_2", "auto_3", "sex_1", "other"]),
        (
            {"remove_lnc": True, "remove_sex": True},
            ["auto_1", "auto_2", "auto_3", "other"],
        ),
    ],
)
def test_filters(settings, expected):
    assert select_genes(NAMES, GeneConfig(**settings), LISTS) == expected


def test_balancing_samples_as_many_autosomal_genes_as_sex_genes():
    genes = select_genes(NAMES, GeneConfig(balance_autosomal_to_sex=True), LISTS, seed=0)
    assert len(genes) == 2
    assert set(genes) <= LISTS.autosomal
    assert genes == select_genes(NAMES, GeneConfig(balance_autosomal_to_sex=True), LISTS, seed=0)


def test_balancing_lnc_samples_coding_genes():
    genes = select_genes(NAMES, GeneConfig(balance_non_lnc_to_lnc=True), seed=0)
    assert len(genes) == 2
    assert not any(gene.startswith("lnc") for gene in genes)


def test_shuffle_permutes_and_max_genes_truncates():
    shuffled = select_genes(NAMES, GeneConfig(shuffle=True), seed=1)
    assert sorted(shuffled) == sorted(NAMES)
    assert shuffled != list(NAMES)
    assert select_genes(NAMES, GeneConfig(), max_genes=3) == list(NAMES[:3])


def test_filters_name_the_gene_list_they_need():
    with pytest.raises(DataError, match=r"sex_genes"):
        select_genes(NAMES, GeneConfig(remove_sex=True))
    with pytest.raises(DataError, match=r"autosomal_genes"):
        select_genes(NAMES, GeneConfig(remove_autosomal=True))


def test_sex_genes_are_dropped_without_an_autosomal_list():
    only_sex = io.GeneLists(autosomal=None, sex=LISTS.sex)

    genes = select_genes(NAMES, GeneConfig(remove_sex=True), only_sex)

    assert set(genes) == set(NAMES) - set(LISTS.sex)


def test_removing_every_gene_is_an_error():
    with pytest.raises(DataError, match="remove every gene"):
        select_genes(NAMES, GeneConfig(only_lnc=True, remove_lnc=True))


# ---------------------------------------------------------------- cells


@pytest.mark.parametrize("role", ["train", "eval"])
def test_mixed_sex_cells_are_removed_only_when_requested(adata, role):
    adata.obs["sex"] = adata.obs["sex"].astype("string")
    adata.obs.iloc[:2, adata.obs.columns.get_loc("sex")] = ["MiX", None]
    assert filter_cells(adata, load_config(), role).n_obs == adata.n_obs
    config = load_config(overrides={"data.include_mixed_sex": False})
    kept = filter_cells(adata, config, role)
    assert kept.obs_names.equals(adata.obs_names[~adata.obs.sex.str.lower().isin(["mix"])])


def test_sex_and_cell_type_filters(adata):
    config = load_config(overrides={"data.sex": "female", "data.cell_type": "Neuron"})
    kept = filter_cells(adata, config, "eval")
    assert set(kept.obs["sex"]) == {"female"}
    assert set(kept.obs["afca_annotation_broad"]) == {"neuron"}


def test_unknown_cell_type_lists_the_real_ones(adata):
    with pytest.raises(DataError, match="glia"):
        filter_cells(adata, load_config(overrides={"data.cell_type": "astrocyte"}), "train")


def test_column_split_sends_values_to_each_side(adata):
    split = {
        "method": "column",
        "column": "genotype",
        "train": ["control"],
        "test": ["AB42"],
    }
    config = load_config(overrides={"data.split": split})
    assert set(filter_cells(adata, config, "train").obs["genotype"]) == {"control"}
    assert set(filter_cells(adata, config, "eval").obs["genotype"]) == {"ab42"}


def test_max_cells_subsamples_training_only(adata):
    config = load_config(overrides={"data.max_cells": 50})
    assert filter_cells(adata, config, "train").n_obs == 50
    assert filter_cells(adata, config, "eval").n_obs > 50


def test_validation_split_is_stratified_and_disjoint(adata):
    train, validation = train_validation_split(adata.obs["age"], 0.25, "classification", seed=0)
    assert len(validation) == 100
    assert set(train).isdisjoint(validation)
    counts = adata.obs["age"].iloc[validation].value_counts(normalize=True)
    assert (counts - adata.obs["age"].value_counts(normalize=True)).abs().max() < 0.02


# --------------------------------------------------------- preprocessor


def test_classes_are_in_numeric_order(adata):
    fitted = Preprocessor.fit(adata, load_config(), list(adata.var_names))
    assert fitted.classes == ("5", "30", "50", "70")
    labels = fitted.labels(adata)
    assert np.array_equal(np.asarray(fitted.classes)[labels], adata.obs["age"].astype(str))


def test_non_numeric_classes_sort_alphabetically(adata):
    config = load_config(overrides={"data.target": "genotype"})
    assert Preprocessor.fit(adata, config, list(adata.var_names)).classes == (
        "ab42",
        "control",
    )


def test_features_follow_the_fitted_gene_order_and_stay_sparse(adata):
    genes = list(adata.var_names[[5, 2, 9]])
    fitted = Preprocessor.fit(adata, load_config(), genes)
    x = fitted.features(adata)
    assert sparse.issparse(x)
    np.testing.assert_array_equal(x.toarray(), adata[:, genes].X.toarray())


def test_scaling_statistics_come_from_training_cells_only(adata):
    config = load_config(overrides={"normalize": True})
    train, other = adata[:300], adata[300:]
    fitted = Preprocessor.fit(train, config, list(adata.var_names))

    expected = np.log1p(train.X.toarray())
    np.testing.assert_allclose(fitted.mean, expected.mean(axis=0), rtol=1e-4)
    np.testing.assert_allclose(fitted.scale, expected.std(axis=0), rtol=1e-3)

    scaled = fitted.features(train)
    np.testing.assert_allclose(scaled.mean(axis=0), 0, atol=1e-4)
    np.testing.assert_allclose(scaled.std(axis=0), 1, atol=1e-3)
    held_out = fitted.features(other)
    np.testing.assert_allclose(
        held_out,
        (np.log1p(other.X.toarray()) - fitted.mean) / fitted.scale,
        rtol=1e-4,
        atol=1e-5,
    )


def test_constant_genes_do_not_divide_by_zero(adata):
    adata.X = sparse.csr_matrix(np.hstack([adata.X.toarray()[:, :-1], np.ones((adata.n_obs, 1))]))
    fitted = Preprocessor.fit(
        adata, load_config(overrides={"normalize": True}), list(adata.var_names)
    )
    assert np.isfinite(fitted.features(adata)).all()


def test_highly_variable_selection_keeps_a_subset_in_order(adata):
    config = load_config(overrides={"genes.highly_variable": 20})
    fitted = Preprocessor.fit(adata, config, list(adata.var_names))
    assert len(fitted.genes) == 20
    positions = adata.var_names.get_indexer(fitted.genes)
    assert (np.diff(positions) > 0).all()


def test_variable_genes_follow_the_corrected_matrix_without_modifying_it(adata):
    raw = load_config(overrides={"genes.highly_variable": 20})
    corrected = raw.with_overrides({"data.batch_corrected": True})
    genes = list(adata.var_names)
    counts = adata.X.toarray()
    scaled = counts * (1e4 / counts.sum(axis=1, keepdims=True))
    adata.layers["scvi_normalized"] = scaled.copy()
    expected = Preprocessor.fit(adata, corrected, genes).genes
    adata.X = adata.X[:, ::-1].copy()
    assert Preprocessor.fit(adata, raw, genes).genes != expected
    assert Preprocessor.fit(adata, corrected, genes).genes == expected
    np.testing.assert_array_equal(adata.layers["scvi_normalized"], scaled)


def test_regression_targets_are_floats(adata):
    config = load_config(overrides={"model.task": "regression"})
    fitted = Preprocessor.fit(adata, config, list(adata.var_names))
    assert fitted.classes is None
    assert fitted.labels(adata).dtype == np.float32
    assert set(fitted.labels(adata)) == {5.0, 30.0, 50.0, 70.0}


def test_unseen_labels_and_missing_genes_are_errors(adata):
    fitted = Preprocessor.fit(adata[adata.obs["age"] != "70"], load_config(), list(adata.var_names))
    with pytest.raises(DataError, match=r"not trained on: \['70'\]"):
        fitted.labels(adata)
    with pytest.raises(DataError, match="genes are not in this dataset"):
        fitted.features(adata[:, :10])


@pytest.mark.parametrize("normalize", [False, True])
def test_missing_genes_can_be_treated_as_undetected(adata, normalize, caplog):
    config = load_config(overrides={"normalize": normalize})
    fitted = Preprocessor.fit(adata, config, list(adata.var_names))
    shuffled = adata[:, list(adata.var_names[10:][::-1])]

    with pytest.raises(DataError, match="genes are not in this dataset"):
        fitted.features(shuffled)
    filled = fitted.features(shuffled, missing_genes="zero")

    counts = adata.X.toarray()
    counts[:, :10] = 0
    undetected = ad.AnnData(sparse.csr_matrix(counts), obs=adata.obs, var=adata.var)
    expected = fitted.features(undetected)
    as_dense = lambda x: x.toarray() if sparse.issparse(x) else x  # noqa: E731
    np.testing.assert_allclose(as_dense(filled), as_dense(expected), rtol=1e-6)
    assert "10 of the model's 60 genes" in caplog.text


@pytest.mark.parametrize("normalize", [False, True])
def test_save_and_load_round_trip(adata, tmp_path, normalize):
    config = load_config(overrides={"normalize": normalize})
    fitted = Preprocessor.fit(adata, config, list(adata.var_names))
    fitted.save(tmp_path / "preprocessor.json")
    loaded = Preprocessor.load(tmp_path / "preprocessor.json")

    assert loaded.genes == fitted.genes
    assert loaded.classes == fitted.classes
    a, b = fitted.features(adata), loaded.features(adata)
    np.testing.assert_allclose(
        a.toarray() if sparse.issparse(a) else a,
        b.toarray() if sparse.issparse(b) else b,
    )


# ------------------------------------------------- precision and bad input


@pytest.mark.parametrize("as_sparse", [True, False])
def test_scaling_statistics_stay_accurate_at_scale(as_sparse):
    """float32 accumulation loses these; the column with std 0.5 came out as 'constant'."""
    from clocksmith.data.prepare import _column_moments

    rng = np.random.default_rng(0)
    n = 300_000
    x = np.column_stack(
        [rng.poisson(600, n), rng.normal(1000, 0.5, n), rng.poisson(3, n), np.full(n, 7.0)]
    ).astype(np.float32)
    exact = x.astype(np.float64)

    mean, std = _column_moments(sparse.csr_matrix(x) if as_sparse else x)

    np.testing.assert_allclose(mean, exact.mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(std[:3], exact.std(axis=0)[:3], rtol=1e-3)
    assert std[3] == 1.0


def test_missing_targets_are_refused(adata):
    adata.obs["age"] = adata.obs["age"].astype(object)
    adata.obs.iloc[:3, adata.obs.columns.get_loc("age")] = np.nan
    with pytest.raises(DataError, match="3 cells have no value for 'age'"):
        Preprocessor.fit(adata, load_config(), list(adata.var_names))


def test_unknown_target_column_lists_the_real_ones(adata):
    config = load_config(overrides={"data.target": "nope"})
    with pytest.raises(DataError, match=r"'nope', which is not an \.obs column.*genotype"):
        Preprocessor.fit(adata, config, list(adata.var_names))


def test_regression_on_categories_is_explained(adata):
    config = load_config(overrides={"model.task": "regression", "data.target": "genotype"})
    fitted = Preprocessor.fit(adata, config, list(adata.var_names))
    with pytest.raises(DataError, match="Regression needs a numeric target"):
        fitted.labels(adata)


def test_a_class_with_one_cell_cannot_be_split():
    labels = pd.Series(["5"] * 10 + ["30"] * 10 + ["70"])
    with pytest.raises(DataError, match="'70' has a single training cell"):
        train_validation_split(labels, 0.2, "classification", seed=0)


def test_holdout_smaller_than_the_number_of_groups_is_explained(adata):
    with pytest.raises(DataError, match="cannot give every one of the 4 groups"):
        split_indices(adata.obs, 2, ("age",), seed=0)


def test_sex_filter_ignores_capitalisation(adata):
    adata.obs["sex"] = adata.obs["sex"].astype(str).str.capitalize()
    kept = filter_cells(adata, load_config(overrides={"data.sex": "female"}), "train")
    assert set(kept.obs["sex"]) == {"Female"}


def test_fraction_uses_full_dataset_size_before_filters_and_rounds_once(project):
    config = project.with_overrides({"holdout.n_cells": 0.1, "data.sex": "male"})
    cells = make_adata(403)
    path = create_holdout(config, cells)
    record = json.loads(path.read_text())
    assert record["settings"]["n_cells"] == 0.1
    assert len(record["held_out"]) == 40
    assert held_out_mask(config.with_overrides({"seed": 7}), cells).sum() == 40


def test_fraction_is_a_target_for_whole_libraries(project):
    obs = library_obs()
    cells = ad.AnnData(obs=obs)
    config = project.with_overrides({"holdout.group_by": "library", "holdout.n_cells": 0.2})
    mask = held_out_mask(config, cells)
    assert mask.sum() == round(0.2 * cells.n_obs)
    assert not set(obs.loc[mask, "library"]) & set(obs.loc[~mask, "library"])


def test_existing_split_beats_a_new_fraction_and_warns(project, caplog):
    cells, original = held_out_of(project)
    config = project.with_overrides({"holdout.n_cells": 0.1})
    np.testing.assert_array_equal(held_out_mask(config, cells), original)
    assert "Kept the existing split" in caplog.text
