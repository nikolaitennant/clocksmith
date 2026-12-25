"""Exercise a built wheel outside any checkout on every supported operating system."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path


def installed_test() -> None:
    """Check imports, packaged defaults, training, artifact verification and prediction."""
    from importlib import import_module, resources

    import anndata as ad
    import numpy as np
    import pandas as pd

    import clocksmith as cs

    assert Path(cs.__file__).is_relative_to(Path(sys.prefix))
    for old, current in (
        ("contrasts", "genes.contrasts"),
        ("frozen", "batch_correction.frozen"),
        ("plots", "pipeline.plots"),
        ("pretrained", "clocks.pretrained"),
        ("studies.query", "studies.transfer.query"),
        ("studies.replication_report", "studies.report.replication"),
    ):
        previous = import_module(f"clocksmith.{old}")
        assert previous is import_module(f"clocksmith.{current}")
        parent, _, attr = f"clocksmith.{old}".rpartition(".")
        assert getattr(import_module(parent), attr) is previous
    assert resources.files("clocksmith.studies.report").joinpath("trajectory.js").is_file()
    assert cs.load_config().batch_correction.portable
    assert "gated_mlp" in cs.catalog()["models"]
    gallery = cs.gallery(Path("catalog")).read_text(encoding="utf-8")
    for name in (
        "build-a-clock.ipynb",
        "study.yaml",
        "studies.md",
        "models.md",
        "clock_collection.py",
    ):
        assert f'/{name}"' in gallery, f"Missing installed catalog link to {name}"
    cells = ad.AnnData(
        np.random.default_rng(4).poisson(2, (100, 20)).astype(np.float32),
        obs=pd.DataFrame({"age": np.tile([3, 14], 50)}, index=[f"c{i}" for i in range(100)]),
    )
    run = cs.train(
        cells,
        model="gated_mlp",
        dataset="tiny",
        device="cpu",
        settings={
            "training.epochs": 1,
            "holdout.n_cells": 20,
            "evaluation.plots": False,
            "mlp.hidden_layers": [16, 8],
        },
    )
    sha = cs.package_clock(
        run.run_dir,
        "demo",
        name="smoke",
        version="1",
        species="test",
        tissue="test",
        units="days",
        citation="demo",
        license="private",
        description="Synthetic",
    )
    fresh = cs.load_pretrained("demo", sha256=sha)
    from clocksmith.utils.device import resolve_device

    # Compare the original and packaged weights on each backend independently.
    reference = None
    for backend in dict.fromkeys(("cpu", str(resolve_device()))):
        before = cs.predict(run.run_dir, cells, device=backend)
        after = fresh.predict(cells, device=backend)
        keys = ["probability_3", "probability_14", "expected_age"]
        np.testing.assert_allclose(before[keys], after[keys], atol=1e-5)
        np.testing.assert_array_equal(before.predicted, after.predicted)
        if reference is None:
            reference = before.expected_age
        drift = np.max(np.abs(reference - before.expected_age))
        sys.stdout.write(f"Round trip passed on {backend}, max age difference from CPU {drift}\n")
    cells.obs["animal"] = [f"mouse-{i % 10}" for i in range(len(cells))]
    study = cs.prepare(cells, age="age", sample="animal", units="months")
    assert not cs.inspect_data(cells)["layers"]
    assert study.bulk().cells.n_obs == 10

    # The assay covers one of two genes but only a tenth of the absolute weight.
    weights = pd.Series([9, -1], index=["A", "B"])
    panel = cs.coefficient_coverage(weights, available=["B"])
    assert panel["coverage"] == 0.5
    assert panel["coefficient_coverage"] == 0.1

    # Two cells from a single animal count once. An age on a cut starts the next band.
    readings = pd.DataFrame(
        {
            "animal": ["a", "a", "b", "c"],
            "age": [3, 3, 5, 10],
            "predicted": [1, 3, 8, 9],
            "site": ["west", "west", "west", "east"],
            "batch": [1, 1, 1, 1],
        }
    )
    transfer = cs.import_predictions(
        readings, sample="animal", target="age", units="months", provenance="simulation"
    )
    bands = transfer.age_errors(cuts=[10])
    assert bands.samples.tolist() == [2, 1]
    np.testing.assert_allclose(bands.mean_error, [1, -1])
    np.testing.assert_allclose(bands.mae, [2, 1])
    shared = transfer.age_errors(cuts=[10], compare_shared=True)
    np.testing.assert_allclose(shared.shared_prediction, [19 / 3, 19 / 3])
    np.testing.assert_allclose(shared.mae_saved, [1 / 3, 8 / 3])
    joint = transfer.age_errors(by=["site", "batch"], compare_shared=True)
    assert joint.set_index("site").samples.to_dict() == {"east": 1, "west": 2}
    assert joint.set_index("site").shared_prediction.to_dict() == {"east": 9, "west": 5}
    pooled = transfer.age_errors(shared_by=["site", "batch"])
    assert pooled.singletons.item() == 1
    np.testing.assert_allclose(pooled.mae_saved, [-2 / 3])
    overlap = cs.age_overlap(readings, sample="animal", age="age", by="site", max_gap=5)
    assert overlap.set_index("group").with_peers.to_dict() == {"east": 1, "west": 1}

    # Exercise the installed package with freshly resolved pandas and the bundled chart.
    def cohort(seed: int) -> cs.AgeTrajectory:
        raw = cs.datasets.synthetic(seed=seed)
        raw.obs["animal"] = f"{seed}-" + raw.obs["animal"]
        data = cs.prepare(raw, age="age", sample="animal", units="months", preprocessing="raw")
        return cs.age_trajectory(data)

    with tempfile.TemporaryDirectory() as tmp:
        check = cs.replicate_genes(cohort(9), cohort(23), {"panel": ["gene-1", "gene-2"]})
        assert check.summary.measured.item() == 2
        assert 'id="profiles"' in check.report(tmp).read_text(encoding="utf8")
    sys.stdout.write(f"{sys.platform} {sys.version} {cs.__version__} {cs.__file__}\n")


def check_wheel() -> None:
    """Use a separate virtual environment with only wheel dependencies."""
    (wheel,) = Path("dist").resolve().glob("clocksmith-*.whl")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        env = folder / "env"
        scripts = env / ("Scripts" if os.name == "nt" else "bin")
        python = scripts / ("python.exe" if os.name == "nt" else "python")
        cli = scripts / ("clocksmith.exe" if os.name == "nt" else "clocksmith")
        os.environ["CLOCKSMITH_CACHE"] = str(folder / "cache")
        subprocess.run(["uv", "venv", "--python", "3.12", env], check=True, cwd=folder)
        subprocess.run(["uv", "pip", "install", "--python", python, wheel], check=True, cwd=folder)
        subprocess.run(["uv", "pip", "check", "--python", python], check=True, cwd=folder)
        subprocess.run([cli, "--version"], check=True, cwd=folder)
        subprocess.run([cli, "demo"], check=True, cwd=folder)
        assert (folder / "results/demo/index.html").is_file()
        subprocess.run(
            [python, "-I", Path(__file__).resolve(), "--installed"], check=True, cwd=folder
        )
        subprocess.run(
            ["uv", "pip", "install", "--python", python, f"{wheel}[lab]"], check=True, cwd=folder
        )
        subprocess.run(["uv", "pip", "check", "--python", python], check=True, cwd=folder)
        script = Path(__file__).with_name("launcher_check.py").resolve()
        cwd = Path(sys.base_prefix) if os.name == "nt" else folder
        subprocess.run([python, "-I", script], check=True, cwd=cwd)


if __name__ == "__main__":
    if "--installed" in sys.argv:
        installed_test()
    else:
        check_wheel()
