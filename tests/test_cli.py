import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from clocksmith import __version__
from clocksmith.cli import main
from clocksmith.config import load_config
from clocksmith.data import io
from tests.conftest import make_adata


def test_no_arguments_explains_how_to_start(capsys):
    assert main([]) == 0
    help_text = capsys.readouterr().out
    assert "clocksmith demo" in help_text
    assert "clocksmith inspect" in help_text


def test_malformed_override_is_a_command_line_error(capsys):
    with pytest.raises(SystemExit) as error:
        main(["train", "-s", "cnn.filters=[32,64"])
    assert error.value.code == 2
    assert "invalid YAML value for 'cnn.filters'" in capsys.readouterr().err


def test_demo_reports_errors_for_held_out_animals(tmp_path, capsys):
    folder = tmp_path / "first study"
    assert main(["demo", "--output", str(folder)]) == 0
    captured = capsys.readouterr()
    output = captured.out
    assert "Training ridge" not in captured.err
    assert "Simulated" in output
    assert "18 animals" in output
    assert str((folder / "index.html").resolve()) in output
    report = (folder / "index.html").read_text(encoding="utf8")
    assert "Simulated counts" in report
    assert "Mean absolute error (months)" in report
    assert "Training mean" in report
    assert "Training mean" in output
    assert report.index("Simple controls") < report.index("Validation ranking")
    methods = (folder / "methods.md").read_text(encoding="utf8")
    assert "432 cells contributed to 18 pooled profiles" in methods
    assert "Accuracy" not in methods
    card = (folder / "model-card.md").read_text(encoding="utf8")
    assert "Training age labels were 3, 12, 24." in card
    assert "Simulated counts" in card
    assert "clocksmith demo" in (folder / "reproduce.txt").read_text(encoding="utf8")
    samples = pd.read_csv(folder / "predictions.csv")
    assert len(samples) == samples.animal.nunique() == 18
    splits = pd.read_csv(folder / "splits.csv")
    for fold, group in splits.groupby("fold"):
        test = group[group.partition == "test"]
        assert set(test["sample"]) == set(samples[samples.clocksmith_fold == fold].animal)
        assert group["sample"].is_unique
    mae = (samples.predicted - samples.age).abs().mean()
    assert f"{mae:.2f}" in output
    controls = pd.read_csv(folder / "controls.csv")
    assert set(controls.control) == {"median", "depth", "training_mean"}
    for control, part in controls.groupby("control"):
        assert set(part["sample"]) == set(samples.animal)
        error = (part.predicted - part.observed).abs().mean()
        assert f"{error:.2f}" in output
        if control in ("median", "training_mean"):
            for fold, rows in part.groupby("fold"):
                train = splits[(splits.fold == fold) & (splits.partition == "train")]
                ages = samples[samples.animal.isin(train["sample"])].age
                expected = ages.median() if control == "median" else ages.mean()
                assert rows.predicted.eq(expected).all()


def test_demo_leaves_other_files_alone(tmp_path, capsys):
    report = tmp_path / "index.html"
    report.write_text("keep this", encoding="utf8")
    assert main(["demo", "--output", str(tmp_path)]) == 1
    assert "--output" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [report]
    assert report.read_text(encoding="utf8") == "keep this"


def test_demo_depth_uses_training_scale_only(tmp_path, capsys):
    from clocksmith.datasets import synthetic

    assert main(["demo", "--output", str(tmp_path)]) == 0
    splits = pd.read_csv(tmp_path / "splits.csv")
    controls = pd.read_csv(tmp_path / "controls.csv")
    cells = synthetic()
    animals = cells.obs.animal
    depth = pd.Series(np.asarray(cells.X.sum(axis=1)).ravel(), index=animals.index)
    x = np.log1p(depth.groupby(animals, observed=True).sum().astype(float))
    y = cells.obs.age.groupby(animals, observed=True).first().astype(float)
    for fold, part in splits.groupby("fold"):
        train = part.loc[part.partition == "train", "sample"]
        test = part.loc[part.partition == "test", "sample"]
        # Independent solution for one standardised variable and ridge penalty 1.
        z = (x - x.loc[train].mean()) / x.loc[train].std(ddof=0)
        beta = z.loc[train] @ (y.loc[train] - y.loc[train].mean()) / (len(train) + 1)
        expected = y.loc[train].mean() + z.loc[test] * beta
        rows = controls[(controls.control == "depth") & (controls.fold == fold)]
        np.testing.assert_allclose(rows.set_index("sample").loc[test].predicted, expected)
    assert "Depth alone" in capsys.readouterr().out
    assert "beating the clock" in (tmp_path / "index.html").read_text(encoding="utf8")


@pytest.fixture
def config_file(project, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(project.to_dict()))
    return path


def test_full_workflow(config_file, tmp_path, capsys):
    assert main(["setup", "-c", str(config_file)]) == 0
    assert "Held out 100 of 400 cells" in capsys.readouterr().out

    assert main(["train", "-c", str(config_file), "--name", "first", "-s", "model.name=mlp"]) == 0
    out = capsys.readouterr().out
    assert "validation  accuracy" in out
    assert "held-out    accuracy" in out

    assert main(["evaluate", "-c", str(config_file)]) == 0
    assert "held-out" in capsys.readouterr().out

    cells = tmp_path / "new_cells.h5ad"
    make_adata(30, seed=5).write_h5ad(cells)
    output = tmp_path / "scored.csv"
    assert main(["predict", str(cells), "-c", str(config_file), "-o", str(output)]) == 0
    assert len(pd.read_csv(output)) == 30

    assert main(["runs", "-c", str(config_file)]) == 0
    assert "first" in capsys.readouterr().out


def test_overrides_are_parsed_as_yaml(config_file, capsys):
    main(["setup", "-c", str(config_file)])
    assert main(["train", "-c", str(config_file), "--no-eval", "-s", "cnn.filters=[8]"]) == 0
    assert "held-out" not in capsys.readouterr().out


def test_errors_are_reported_without_a_traceback(config_file, capsys):
    assert main(["train", "-c", str(config_file), "-s", "data.target=nope"]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ")
    assert "'nope'" in captured.err
    assert "Traceback" not in captured.err


def test_bad_setting_names_the_key(config_file, capsys):
    assert main(["train", "-c", str(config_file), "-s", "training.epoch=3"]) == 1
    assert "training.epoch" in capsys.readouterr().err


def test_init_writes_a_loadable_config_and_never_overwrites(tmp_path, capsys):
    path = tmp_path / "clocksmith.yaml"
    assert main(["init", str(path)]) == 0
    assert load_config(path) == load_config()
    assert main(["init", str(path)]) == 1
    assert "already exists" in capsys.readouterr().err


def test_clocksmith_yaml_in_the_working_directory_is_used(project, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    settings = yaml.safe_load((tmp_path / "clocksmith.yaml").read_text())
    settings["data"]["name"] = "from_the_local_file"
    (tmp_path / "clocksmith.yaml").write_text(yaml.safe_dump(settings))

    assert main(["runs"]) == 0
    assert "from_the_local_file" in capsys.readouterr().out


def test_runs_with_nothing_trained(config_file, capsys):
    assert main(["runs", "-c", str(config_file)]) == 0
    assert "No runs" in capsys.readouterr().out


def test_module_entry_point_reports_the_version():
    done = subprocess.run(
        [sys.executable, "-m", "clocksmith", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == f"clocksmith {__version__}"


def test_setup_reports_how_many_cells_are_held_out(config_file, capsys):
    assert main(["setup", "-c", str(config_file)]) == 0
    assert capsys.readouterr().out.startswith("Held out 100 of 400 cells for evaluation")


def test_init_can_write_a_preset(tmp_path):
    path = tmp_path / "timeflies.yaml"
    assert main(["init", str(path), "--preset", "timeflies"]) == 0
    assert load_config(path) == load_config(preset="timeflies")


def test_train_applies_a_preset_over_the_config_file_and_settings_over_both(config_file):
    main(["setup", "-c", str(config_file)])
    command = ["train", "-c", str(config_file), "--preset", "timeflies", "--no-eval"]
    assert main([*command, "--name", "timeflies", "-s", "training.epochs=2"]) == 0

    project = load_config(config_file)
    stored = load_config(io.dataset_dir(project) / "timeflies" / "config.yaml")
    assert stored.cnn.filters == (32, 64, 128)
    assert stored.training.batch_size == 250
    assert stored.training.epochs == 2


def test_acceleration_compares_groups_of_a_new_file(config_file, tmp_path, capsys):
    main(["setup", "-c", str(config_file)])
    main(["train", "-c", str(config_file), "--name", "clock", "-s", "model.name=mlp"])
    cells = tmp_path / "experiment.h5ad"
    make_adata(200, seed=3)[:, 4:].write_h5ad(cells)
    output = tmp_path / "acceleration.csv"
    capsys.readouterr()

    command = ["acceleration", str(cells), "-c", str(config_file), "-o", str(output)]
    command += ["--by", "genotype", "--reference", "control", "--within", "age"]
    assert main([*command, "--missing-genes", "zero"]) == 0

    table = pd.read_csv(output)
    assert list(table["genotype"].unique()) == ["ab42"]
    assert list(table["age"].astype(str)) == ["5", "30", "50", "70", "all"]
    assert "difference" in capsys.readouterr().out


def test_importing_the_package_loads_no_model_library():
    """PyTorch and XGBoost clash on macOS, so neither may load until a model needs it."""
    code = "import sys, clocksmith; print(sorted({'torch', 'xgboost'} & set(sys.modules)))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_a_missing_input_file_is_named_without_a_traceback(config_file, capsys):
    with pytest.raises(SystemExit):
        main(["predict", "no_such_cells.h5ad", "-c", str(config_file)])
    err = capsys.readouterr().err
    assert "no_such_cells.h5ad" in err
    assert "Traceback" not in err


def test_file_system_errors_are_reported_without_a_traceback(tmp_path, capsys):
    assert main(["init", str(tmp_path / "no_such_folder" / "config.yaml")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ")
    assert "no_such_folder" in err


def test_training_shows_its_progress_without_being_asked(config_file, capsys):
    main(["setup", "-c", str(config_file)])
    capsys.readouterr()
    assert main(["train", "-c", str(config_file), "-s", "training.epochs=2"]) == 0
    captured = capsys.readouterr()

    assert "epoch 1/2" in captured.err
    assert "Kept the weights from epoch" in captured.err
    # The run directory is reported once, on standard output.
    assert "Saved run to" not in captured.err
    assert "Run saved to" in captured.out


def test_quiet_hides_progress_but_not_results(config_file, capsys):
    main(["setup", "-c", str(config_file)])
    capsys.readouterr()
    assert main(["train", "-q", "-c", str(config_file), "-s", "training.epochs=2"]) == 0
    captured = capsys.readouterr()

    assert "epoch" not in captured.err
    assert "held-out" in captured.out


def test_warnings_are_marked_as_warnings(config_file, tmp_path, capsys):
    main(["setup", "-c", str(config_file)])
    main(["train", "-c", str(config_file), "-s", "model.name=mlp"])
    cells = tmp_path / "experiment.h5ad"
    make_adata(120, seed=3).write_h5ad(cells)
    capsys.readouterr()

    command = ["acceleration", str(cells), "-c", str(config_file), "-o", str(tmp_path / "a.csv")]
    assert main([*command, "--by", "genotype", "--reference", "control"]) == 0
    assert "warning: No sample column given" in capsys.readouterr().err


def test_setup_accepts_the_timeflies_preset(config_file, capsys):
    assert main(["setup", "-c", str(config_file), "--preset", "timeflies"]) == 0
    assert "Held out 40 of 400 cells" in capsys.readouterr().out
