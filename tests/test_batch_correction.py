"""scVI batch correction, on synthetic data with a planted batch effect."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import clocksmith
from clocksmith.batch_correction import LATENT_KEY, batch_correct
from clocksmith.data import io
from clocksmith.data.holdout import held_out_mask
from clocksmith.errors import DataError
from tests.conftest import AGES

pytest.importorskip("scvi")

pytestmark = pytest.mark.filterwarnings("ignore")  # scvi and lightning warn freely

N_GENES = 60
BATCH_GENES = slice(40, 60)


def make_batched(n_cells=600, seed=0):
    """Counts with an age signal in genes 0-39 and a batch effect in genes 40-59.

    Batch is balanced across ages, so the two can be separated.
    """
    rng = np.random.default_rng(seed)
    age = rng.choice(AGES, size=n_cells)
    batch = rng.choice(["a", "b"], size=n_cells)
    counts = rng.poisson(2.0, size=(n_cells, N_GENES)).astype(np.float32)
    for i, label in enumerate(AGES):
        counts[age == label, i * 10 : (i + 1) * 10] += rng.poisson(8.0, ((age == label).sum(), 10))
    counts[batch == "b", BATCH_GENES] += rng.poisson(12.0, ((batch == "b").sum(), 20))
    obs = pd.DataFrame(
        {"age": pd.Categorical(age), "dataset": pd.Categorical(batch)},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    names = [f"gene_{i}" for i in range(N_GENES)]
    return ad.AnnData(sparse.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=names))


@pytest.fixture
def batched(project):
    make_batched().write_h5ad(project.data.file)
    return project.with_overrides(
        {"batch_correction": {"max_epochs": 400, "n_latent": 8, "n_hidden": 64, "n_layers": 1}}
    )


def batch_gap(adata, matrix):
    """Mean log-expression difference between batches in the batch-effect genes."""
    logged = np.log1p(matrix[:, BATCH_GENES])
    is_b = (adata.obs["dataset"] == "b").to_numpy()
    return float(logged[is_b].mean() - logged[~is_b].mean())


def test_correction_removes_the_batch_effect_and_keeps_the_age_signal(batched):
    path = batch_correct(batched)
    assert path == io.dataset_dir(batched) / "batch_corrected.h5ad"

    original, corrected = io.load(batched), ad.read_h5ad(path)
    assert corrected.obs_names.equals(original.obs_names)
    assert corrected.var_names.equals(original.var_names)
    assert list(corrected.obs.columns) == list(original.obs.columns)
    np.testing.assert_array_equal(corrected.X.toarray(), original.X.toarray())
    assert corrected.obsm[LATENT_KEY].shape == (original.n_obs, 8)

    layer = corrected.layers["scvi_normalized"]
    np.testing.assert_allclose(layer.sum(axis=1), 1e4, rtol=1e-3)
    held_out = held_out_mask(batched, original)
    for name, rows in (("training", ~held_out), ("held-out", held_out)):
        before = batch_gap(original[rows], original.X.toarray()[rows])
        after = batch_gap(corrected[rows], layer[rows])
        assert before > 1.0
        assert abs(after) < 0.15 * before, (name, before, after)

    result = clocksmith.train(
        batched.with_overrides(
            {"data.batch_corrected": True, "model.name": "mlp", "normalize": True}
        ),
        name="corrected",
    )
    assert result.evaluation["accuracy"] > 0.9


def test_a_batch_that_is_also_a_class_is_warned_about(batched, caplog):
    cells = io.load(batched)
    cells.obs["dataset"] = pd.Categorical(np.where(cells.obs["age"] == "5", "a", "b"))
    cells.write_h5ad(batched.data.file)

    batch_correct(batched.with_overrides({"batch_correction.max_epochs": 2}))

    assert "'dataset' separates age 5 from the rest" in caplog.text


def test_missing_batch_column_and_unseen_batches_are_errors(batched):
    with pytest.raises(DataError, match=r"'plate', which is not in \.obs"):
        batch_correct(batched.with_overrides({"batch_correction.batch_column": "plate"}))

    cells = io.load(batched)
    held_out = held_out_mask(batched, cells)
    dataset = cells.obs["dataset"].astype(str).to_numpy()
    dataset[held_out] = "c"
    cells.obs["dataset"] = pd.Categorical(dataset)
    cells.write_h5ad(batched.data.file)
    with pytest.raises(DataError, match=r"no training cell has: \['c'\]"):
        batch_correct(batched)


def test_training_on_corrected_data_requires_running_correction_first(batched):
    with pytest.raises(DataError, match="clocksmith batch-correct"):
        clocksmith.train(batched.with_overrides({"data.batch_corrected": True}))


def test_scvi_excludes_validation_and_refuses_a_new_selection(batched):
    cfg = batched.with_overrides({"batch_correction.max_epochs": 2})
    corrected = ad.read_h5ad(batch_correct(cfg))
    result = clocksmith.train(
        cfg.with_overrides({"data.batch_corrected": True, "model.name": "logistic"})
    )
    import json

    record = json.loads((result.run_dir / "run.json").read_text())
    assert corrected.uns["clocksmith_scvi_n_train"] == record["n_train_cells"]
    with pytest.raises(DataError, match="different scVI settings"):
        clocksmith.train(
            cfg.with_overrides({"data.batch_corrected": True, "batch_correction.portable": False})
        )
    with pytest.raises(DataError, match="training IDs"):
        clocksmith.train(cfg.with_overrides({"data.batch_corrected": True, "seed": 101}))


def test_study_correction_keeps_validation_and_test_out(tmp_path):
    cells = make_batched()
    cells.obs["library"] = [f"{age}-{i % 4}" for i, age in enumerate(cells.obs.age)]
    study = clocksmith.prepare(
        cells, age="age", sample="library", batch="dataset", preprocessing="scvi"
    )
    result = clocksmith.benchmark(
        study,
        models=["ridge"],
        folds=4,
        device="cpu",
        correction={"max_epochs": 2, "n_hidden": 16, "n_layers": 1, "n_latent": 5},
        output=tmp_path,
    )
    assert result.predictions.index.equals(cells.obs_names)
    for fold in result.plan.folds:
        cfg = result.plan.config(fold, 42, "ridge")
        copy = ad.read_h5ad(io.dataset_dir(cfg) / io.BATCH_CORRECTED_FILE)
        assert copy.uns["clocksmith_scvi_n_train"] == cells.obs.library.isin(fold.train).sum()
    clock = result.best()
    assert clock.check_compatibility(cells)["portable"]
    assert len(clock.apply(cells).predictions) == cells.n_obs
    with pytest.raises(DataError, match="overlap"):
        clock.validate(cells)
    with pytest.raises(DataError, match="scVI"):
        clock.apply(cells[:, 1:].copy(), missing_genes="zero")


def test_frozen_model_matches_inference_on_raw_cells_without_refitting(
    batched, tmp_path, monkeypatch
):
    import sys
    import zipfile

    cfg = batched.with_overrides({"batch_correction.max_epochs": 3, "batch_correction.n_layers": 2})
    corrected = ad.read_h5ad(batch_correct(cfg))
    fit = clocksmith.train(
        cfg.with_overrides(
            {
                "data.batch_corrected": True,
                "model.name": "gated_mlp",
                "training.epochs": 2,
                "genes.highly_variable": 24,
            }
        )
    )
    query = io.load(cfg)[:30].copy()
    _, prep, model = clocksmith.load_run(fit.run_dir, device="cpu")
    expected = model.predict(prep.features(corrected[:30]))
    archive = tmp_path / "portable.zip"
    digest = clocksmith.export_clock(fit.run_dir, archive, name="Frozen")
    with zipfile.ZipFile(archive) as z:
        assert "scvi-transform.npz" in z.namelist()
    monkeypatch.setenv("CLOCKSMITH_CACHE", str(tmp_path / "cache"))
    monkeypatch.setitem(sys.modules, "scvi", None)
    clock = clocksmith.load_clock(archive, sha256=digest)
    del query.obs["dataset"]
    pred = clock.predict(query[:, ::-1].copy(), device="cpu")
    np.testing.assert_allclose(pred.filter(regex="^probability_"), expected, atol=1e-5)
    assert clock.check_compatibility(query)["required_genes"] == N_GENES
    assert "scvi_normalized" not in query.layers
    with pytest.raises(DataError, match="encoder"):
        clock.predict(query[:, 1:].copy(), missing_genes="zero")
    with pytest.raises(DataError, match="raw counts"):
        clock.predict(ad.AnnData(query.X / 2, obs=query.obs, var=query.var))


def test_compare_log_and_scvi_on_fixed_samples(tmp_path):
    cells = make_batched()
    cells.obs["library"] = [f"{age}-{i % 4}" for i, age in enumerate(cells.obs.age)]
    study = clocksmith.prepare(
        cells, age="age", sample="library", batch="dataset", units="days", layer="X"
    )
    result = clocksmith.compare_recipes(
        study,
        "ridge",
        preprocessing=["log", "scvi"],
        folds=4,
        device="cpu",
        correction={"max_epochs": 2, "n_hidden": 16, "n_layers": 1, "n_latent": 5},
        output=tmp_path,
    )
    plain = result.benchmarks["log/ridge"].plan
    corrected = result.benchmarks["scvi/ridge"].plan
    assert plain.folds == corrected.folds
    assert plain.correction == {}
    assert corrected.correction["max_epochs"] == 2
    assert result.grid.shape == (1, 2)
    for fold in corrected.folds:
        cfg = corrected.config(fold, 42, "ridge")
        saved = ad.read_h5ad(io.dataset_dir(cfg) / io.BATCH_CORRECTED_FILE)
        assert saved.uns["clocksmith_scvi_n_train"] == cells.obs.library.isin(fold.train).sum()
