"""XGBoost runs in a fresh interpreter.

On macOS it cannot share a process with PyTorch, which the rest of the suite
has loaded by the time these tests run.
"""

import importlib.util
import json
import subprocess
import sys
import textwrap

import pytest
import yaml

import clocksmith

# Checked without importing it, which would poison this process for PyTorch.
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("xgboost") is None, reason="xgboost is not installed"
)

SCRIPT = textwrap.dedent(
    """
    import json, sys
    import clocksmith

    config = clocksmith.load_config(sys.argv[1])
    result = clocksmith.train(config, name="xgb")
    again = clocksmith.evaluate(result.run_dir)
    assert "torch" not in sys.modules, "xgboost runs must not load PyTorch"
    assert (result.run_dir / "history.json").exists()
    assert (result.run_dir / "plots" / "training_curves.png").exists()
    print(json.dumps({"first": result.evaluation, "again": again}))
    """
)


def run_xgboost(project, tmp_path, task):
    clocksmith.create_holdout(project)
    config = project.with_overrides(
        {
            "model.name": "xgboost",
            "model.task": task,
            "xgboost": {"n_estimators": 20, "max_depth": 3},
        }
    )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config.to_dict()))
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


def test_classification(project, tmp_path):
    scores = run_xgboost(project, tmp_path, "classification")
    assert scores["first"]["accuracy"] > 0.9
    assert scores["again"]["confusion_matrix"] == scores["first"]["confusion_matrix"]


@pytest.mark.skipif(importlib.util.find_spec("shap") is None, reason="SHAP is not installed")
def test_multiclass_shap_reconstructs_raw_margins():
    script = textwrap.dedent(
        """
        import numpy as np
        import clocksmith
        from clocksmith.interpret import _shap_values
        from clocksmith.models.classical import ClassicalModel

        x = np.random.default_rng(991).normal(size=(160, 3)).astype(np.float32)
        y = np.digitize(x[:, 0] - x[:, 1], [-0.3, 0.3])
        config = clocksmith.Config().with_overrides(
            {"model.name": "xgboost", "xgboost.n_estimators": 6}
        )
        model = ClassicalModel.from_config(config)
        model.fit(x[:137], y[:137], x[137:145], y[137:145])
        values = _shap_values(model, x[:137], x[145:], 42)
        baseline = model.estimator.predict(x[:137], output_margin=True).mean(axis=0)
        margins = model.estimator.predict(x[145:], output_margin=True)
        np.testing.assert_allclose(values.sum(axis=1) + baseline, margins, rtol=0, atol=1e-5)
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_regression(project, tmp_path):
    scores = run_xgboost(project, tmp_path, "regression")
    assert scores["first"]["r2"] > 0.8
    assert scores["again"]["mse"] == scores["first"]["mse"]


@pytest.mark.skipif(sys.platform != "darwin", reason="the clash is specific to macOS")
def test_mixing_with_pytorch_is_refused_not_fatal(project):
    import torch  # noqa: F401

    clocksmith.create_holdout(project)
    with pytest.raises(clocksmith.ClocksmithError, match="same Python process"):
        clocksmith.train(project.with_overrides({"model.name": "xgboost"}))
