"""Check versioned clock packages against their original predictions."""

import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import clocksmith as cs
from clocksmith.models.numeric import NumericEstimator, numeric_state
from tests.conftest import make_adata

CARD = {
    "name": "Demo",
    "version": "1",
    "units": "days",
    "species": "synthetic",
    "tissue": "synthetic",
    "license": "private",
    "citation": "tutorial",
    "description": "Test only",
}


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CLOCKSMITH_CACHE", str(tmp_path / "model-cache"))


@pytest.mark.parametrize(
    ("model", "task"),
    [
        ("ridge", "classification"),
        ("ordinal", "classification"),
        ("elastic_net", "regression"),
        ("random_forest", "classification"),
        ("random_forest", "regression"),
        ("gated_mlp", "classification"),
    ],
)
def test_numeric_roundtrip(project, model, task, tmp_path):
    cfg = project.with_overrides(
        {
            "model.name": model,
            "model.task": task,
            "evaluation.plots": False,
            "training.epochs": 2,
            "random_forest": {"n_estimators": 6, "n_jobs": 1},
        }
    )
    path = cs.train(cfg).run_dir
    root = tmp_path / "v1"
    digest = cs.package_clock(path, root, trust_local_estimator=True, **CARD)
    clock = cs.load_clock(root, sha256=digest)
    x = make_adata(55, seed=25)
    expected = cs.predict(path, x, device="cpu")
    actual = clock.predict(x, device="cpu")
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False, atol=2e-5, rtol=1e-5)
    assert clock.describe()["units"] == "days"
    with zipfile.ZipFile(root / "fit-001.zip") as archive:
        assert all(not n.endswith((".pkl", ".joblib")) for n in archive.namelist())
        assert b"synthetic_head" not in archive.read("config.yaml")
    with pytest.raises(cs.ClocksmithError, match="destination"):
        cs.package_clock(path, root, trust_local_estimator=True, **CARD)


@pytest.mark.parametrize("n_classes", [2, 3])
def test_default_logistic_probabilities_roundtrip(n_classes, tmp_path):
    x = np.arange(-6, 6, dtype=float).reshape(-1, 1)
    y = np.repeat(np.arange(n_classes), len(x) // n_classes)
    fitted = LogisticRegression().fit(x, y)
    path = tmp_path / "estimator.npz"
    path.write_bytes(numeric_state(fitted, "logistic"))
    restored = NumericEstimator(path, "logistic")
    np.testing.assert_allclose(restored.predict_proba(x), fitted.predict_proba(x))


@pytest.mark.parametrize(
    ("name", "solver", "mode", "iterations", "classes"),
    [
        ("logistic", "liblinear", "auto", [4], 3),
        ("ridge", "newton-cholesky", "auto", [4, 5, 6], 3),
        ("lasso", "saga", "ovr", [4, 5, 6], 3),
        ("logistic", "lbfgs", "multinomial", [4], 2),
        ("ordinal", "lbfgs", "multinomial", [4], 2),
    ],
)
def test_export_rejects_legacy_logistic_links(name, solver, mode, iterations, classes):
    # Recreate fitted attributes even on sklearn versions that removed multi_class.
    outputs = 1 if classes == 2 else classes
    fitted = SimpleNamespace(
        classes_=np.arange(classes),
        solver=solver,
        multi_class=mode,
        n_iter_=np.array(iterations),
        coef_=np.arange(1, outputs + 1, dtype=float)[:, None],
        intercept_=np.zeros(outputs),
    )
    model = SimpleNamespace(models=[fitted]) if name == "ordinal" else fitted
    link = "binary multinomial" if classes == 2 else "multiclass one-vs-rest"
    with pytest.raises(cs.ClocksmithError, match=link):
        numeric_state(model, name)


@pytest.mark.parametrize("source", ["run", "study", "pseudobulk"])
def test_package_uses_the_same_expression_layer_as_training(source, project, tmp_path):
    cells = make_adata(240)
    cells.obs["animal"] = [f"{a}-{i % 4}" for i, a in enumerate(cells.obs.age)]
    del cells.obs["sex"]  # The synthetic generator assigns sex per cell.
    cells.layers["counts"] = cells.X.copy()
    cells.X = cells.X[:, ::-1].copy()
    if source == "run":
        cells.write_h5ad(project.data.file)
        config = project.with_overrides({"model.name": "ridge", "data.layer": "counts"})
        local = cs.load_clock(cs.train(config).run_dir)
    else:
        study = cs.prepare(cells, sample="animal", layer="counts", units="days")
        if source == "pseudobulk":
            study = study.bulk()
        local = study.benchmark(models=["ridge"], folds=3, output=tmp_path / "study").best()
    folder = tmp_path / "bundle"
    digest = cs.package_clock(local, folder, trust_local_estimator=True, **CARD)
    packaged = cs.load_pretrained(folder, sha256=digest)

    query = make_adata(60, seed=7)
    query.obs["animal"] = [f"new-{a}" for a in query.obs.age]
    expected = local.predict(query, layer="X")
    for clock in (local, packaged):
        with pytest.raises(cs.DataError, match="counts"):
            clock.predict(query)
        pd.testing.assert_frame_equal(clock.predict(query, layer="X"), expected, check_dtype=False)
    query.layers["counts"] = query.X.copy()
    query.X = query.X[:, ::-1].copy()
    for clock in (local, packaged):
        pd.testing.assert_frame_equal(clock.predict(query), expected, check_dtype=False)


def test_override_manifest_and_cache_detected(project, tmp_path):
    path = cs.train(project.with_overrides({"training.epochs": 1})).run_dir
    root = tmp_path / "dist"
    digest = cs.package_clock(path, root, **CARD)
    manifest = root / "pretrained.json"
    clock = cs.load_pretrained(manifest, sha256=digest)
    (clock.runs[0] / "config.yaml").write_text("tampered")
    with pytest.raises(cs.ClocksmithError, match="cache"):
        cs.load_pretrained(root, sha256=digest)
    record = json.loads(manifest.read_text())
    record["members"][0]["file"] = "../override.zip"
    manifest.write_text(json.dumps(record))
    with pytest.raises(cs.ClocksmithError, match="checksum"):
        cs.load_pretrained(root, sha256=digest)
    with pytest.raises(cs.ClocksmithError, match="component"):
        cs.load_pretrained(root)
    with pytest.raises(cs.ClocksmithError, match="HTTPS"):
        cs.load_pretrained("https://example.org/pretrained.json")


def test_pack_groups_and_omission_of_private_ids(project, tmp_path):
    x = make_adata(240)
    x.obs["animal"] = [f"secret-{a}-{i % 4}" for i, a in enumerate(x.obs.age)]
    study = cs.prepare(x, age="age", sample="animal", units="days")
    fitted = study.benchmark(models=["ridge"], folds=4, output=tmp_path / "study")
    folder = tmp_path / "bundle"
    digest = cs.package_clock(fitted.best(), folder, trust_local_estimator=True, **CARD)
    fresh = cs.load_pretrained(folder, sha256=digest)
    assert fresh.describe()["fits"] == 4
    assert not fresh.card["training_samples"]
    assert b"secret-" not in (folder / "pretrained.json").read_bytes()
    for archive in folder.glob("*.zip"):
        with zipfile.ZipFile(archive) as z:
            assert not any(b"secret-" in z.read(k) for k in z.namelist())
    actual = fresh.predict(x)
    expected = fitted.best().predict(x)
    np.testing.assert_allclose(expected.expected_age, actual.expected_age, atol=1e-5)
