import json

import numpy as np
import pandas as pd

import clocksmith
from clocksmith import eda
from clocksmith.cli import main


def test_a_column_that_determines_the_target_is_flagged():
    obs = pd.DataFrame(
        {
            "age": pd.Categorical(["5"] * 6 + ["30"] * 6 + ["50"] * 6),
            "dataset": pd.Categorical(["FCA"] * 6 + ["AFCA"] * 12),
            "sex": pd.Categorical(["male", "female"] * 9),
            "library": pd.Categorical(list("aabbcc") * 3),
            "n_counts": np.arange(18.0),
        }
    )

    table = eda.confounders(obs, "age")

    assert table.index[0] == "dataset"
    assert table.loc["dataset", "isolates"] == "5"
    assert table.loc["dataset", "purity"] == 12 / 18
    assert table.loc["sex", "isolates"] == ""
    assert table.loc["library", "isolates"] == ""
    assert "n_counts" not in table.index


def test_one_library_per_class_isolates_every_class():
    obs = pd.DataFrame(
        {
            "age": pd.Categorical(["5"] * 4 + ["30"] * 4),
            "library": pd.Categorical(["a", "b"] * 2 + ["c", "d"] * 2),
        }
    )
    table = eda.confounders(obs, "age")
    assert table.loc["library", "isolates"] == "5, 30"
    assert table.loc["library", "purity"] == 1.0


def test_report_is_written_for_the_filtered_cells(project):
    out_dir = eda.run(project.with_overrides({"data.sex": "female"}))

    summary = json.loads((out_dir / "summary.json").read_text())
    cells = clocksmith.data.io.load(project).obs
    assert summary["n_cells"] == (cells["sex"] == "female").sum()
    assert sum(summary["class_counts"].values()) == summary["n_cells"]
    assert summary["warnings"] == []
    figures = ("class_counts.png", "depth.png", "pca.png", "umap.png", "gene_correlation.png")
    for name in ("report.html", "confounders.csv", *figures):
        assert (out_dir / name).stat().st_size > 0
    report = (out_dir / "report.html").read_text()
    assert "data:image/png;base64," in report
    assert "http" not in report


def test_confounding_is_reported_as_a_warning(project, caplog):
    cells = clocksmith.data.io.load(project)
    cells.obs["dataset"] = pd.Categorical(np.where(cells.obs["age"] == "5", "FCA", "AFCA"))
    cells.write_h5ad(project.data.file)

    out_dir = eda.run(project)

    assert "'dataset' identifies age 5 exactly" in caplog.text
    assert "'dataset' identifies age 5 exactly" in (out_dir / "report.html").read_text().replace(
        "&#x27;", "'"
    )


def test_command_line(project, tmp_path, capsys, monkeypatch):
    import yaml

    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(project.to_dict()))
    assert main(["eda", "-c", str(config)]) == 0
    assert "report.html" in capsys.readouterr().out
