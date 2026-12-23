import pandas as pd
import pytest
import yaml

import clocksmith
from clocksmith import search
from clocksmith.cli import main
from clocksmith.errors import ConfigError

pytest.importorskip("optuna")


@pytest.fixture
def base(project, tmp_path):
    """Path of a base config file for a project whose holdout exists."""
    clocksmith.create_holdout(project)
    path = tmp_path / "base.yaml"
    path.write_text(yaml.safe_dump(project.to_dict()))
    return path


def write(tmp_path, name, spec):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    return path


def test_compare_trains_each_variant_with_its_own_settings(base, tmp_path, project):
    spec = write(
        tmp_path,
        "models.yaml",
        {
            "base": "base.yaml",
            "runs": {
                "cnn": None,
                "mlp": {"model.name": "mlp"},
                "forest": {"model.name": "random_forest"},
            },
        },
    )

    table = search.compare(spec)

    assert list(table.index) == ["cnn", "mlp", "forest"]
    assert list(table["model"]) == ["cnn", "mlp", "random_forest"]
    assert (table["held_out_accuracy"] > 0.9).all()
    assert table["test_unit"].eq("cell").all()
    assert table["weighting"].eq("cell").all()
    out = clocksmith.data.io.dataset_dir(project)
    assert pd.read_csv(out / "models.csv", index_col="run").shape == table.shape
    (run_dir,) = out.glob("models-*-mlp")
    stored = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert stored["model"]["name"] == "mlp"


def test_a_spec_can_start_from_a_preset(base, tmp_path, project):
    spec = write(
        tmp_path,
        "seeds.yaml",
        {"base": "base.yaml", "preset": "timeflies", "runs": {"a": {"seed": 1}, "b": {"seed": 2}}},
    )

    search.compare(spec, {"training.epochs": 2})

    (run_dir,) = (clocksmith.data.io.dataset_dir(project)).glob("seeds-*-b")
    stored = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert stored["cnn"]["filters"] == [32, 64, 128]
    assert stored["seed"] == 2


def test_compare_reports_which_variant_failed(base, tmp_path):
    spec = write(
        tmp_path, "bad.yaml", {"base": "base.yaml", "runs": {"oops": {"data.cell_type": "nope"}}}
    )
    with pytest.raises(clocksmith.ClocksmithError, match=r"Run 'oops' failed.*No cells"):
        search.compare(spec)


def test_grid_search_tries_every_combination_and_never_touches_the_holdout(base, tmp_path, project):
    spec = write(
        tmp_path,
        "grid.yaml",
        {
            "base": "base.yaml",
            "method": "grid",
            "space": {"model.name": ["mlp", "cnn"], "mlp.hidden_layers": [[8], [32, 16]]},
        },
    )

    best, trials = search.tune(spec, {"training.epochs": 4})

    assert len(trials) == 4
    assert {tuple(x) for x in trials["mlp.hidden_layers"]} == {(8,), (32, 16)}
    out = clocksmith.data.io.dataset_dir(project)
    assert len(list(out.glob("grid-*-trial-*/run.json"))) == 4
    assert not list(out.glob("grid-*-trial-*/metrics.json"))

    winner = trials["validation_accuracy"].idxmax()
    assert best.model.name == trials.loc[winner, "model.name"]
    assert clocksmith.load_config(out / "grid-best.yaml") == best
    assert best.training.epochs == 4


def test_random_search_samples_ranges_within_bounds(base, tmp_path):
    spec = write(
        tmp_path,
        "random.yaml",
        {
            "base": "base.yaml",
            "method": "random",
            "n_trials": 3,
            "space": {
                "model.name": ["mlp"],
                "training.learning_rate": {"low": 1e-3, "high": 1e-2, "log": True},
                "training.batch_size": {"low": 16, "high": 64},
            },
        },
    )

    best, trials = search.tune(spec, {"training.epochs": 3})

    assert len(trials) == 3
    assert trials["training.learning_rate"].between(1e-3, 1e-2).all()
    assert trials["training.batch_size"].between(16, 64).all()
    assert isinstance(best.training.batch_size, int)


def test_regression_search_minimises_validation_error(base, tmp_path):
    spec = write(
        tmp_path,
        "reg.yaml",
        {
            "base": "base.yaml",
            "method": "grid",
            "space": {"model.name": ["logistic", "random_forest"]},
        },
    )
    best, trials = search.tune(spec, {"model.task": "regression"})
    assert best.model.name == trials.loc[trials["validation_mae"].idxmin(), "model.name"]


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"space": {}}, "non-empty 'space'"),
        (
            {"method": "grid", "space": {"cnn.dropout": {"low": 0.1, "high": 0.5}}},
            "list of options",
        ),
        ({"method": "annealing", "space": {"cnn.dropout": [0.1]}}, "not one of"),
        ({"space": {"cnn.dropout": "high"}}, r"space\.cnn\.dropout"),
    ],
)
def test_invalid_search_files_are_explained(base, tmp_path, spec, message):
    with pytest.raises(ConfigError, match=message):
        search.tune(write(tmp_path, "s.yaml", {"base": "base.yaml", **spec}))


def test_command_line(base, tmp_path, capsys):
    spec = write(
        tmp_path, "cli.yaml", {"base": "base.yaml", "runs": {"mlp": {"model.name": "mlp"}}}
    )
    assert main(["compare", str(spec)]) == 0
    assert "held_out_accuracy" in capsys.readouterr().out

    space = write(
        tmp_path,
        "space.yaml",
        {"base": "base.yaml", "method": "grid", "space": {"mlp.dropout": [0.0, 0.3]}},
    )
    assert main(["tune", str(space), "-s", "model.name=mlp", "-s", "training.epochs=3"]) == 0
    assert "Best settings written to" in capsys.readouterr().out


def test_a_search_run_again_picks_up_where_it_stopped(base, tmp_path, project):
    settings = {"model.name": "mlp", "training.epochs": 2}
    spec = {"base": "base.yaml", "method": "random", "n_trials": 2}
    spec["space"] = {"mlp.dropout": {"low": 0.0, "high": 0.5}}
    write(tmp_path, "again.yaml", spec)
    _, first = search.tune(tmp_path / "again.yaml", settings)

    write(tmp_path, "again.yaml", {**spec, "n_trials": 3})
    _, trials = search.tune(tmp_path / "again.yaml", settings)

    out = clocksmith.data.io.dataset_dir(project)
    assert len(list(out.glob("again-*-trial-*"))) == 3
    assert len(trials) == 3
    pd.testing.assert_frame_equal(trials.iloc[:2], first)


def test_a_fresh_search_starts_over(base, tmp_path, project):
    settings = {"model.name": "mlp", "training.epochs": 2}
    spec = write(
        tmp_path,
        "fresh.yaml",
        {"base": "base.yaml", "method": "grid", "space": {"mlp.dropout": [0.0]}},
    )
    search.tune(spec, settings)
    _, trials = search.tune(spec, settings, fresh=True)

    out = clocksmith.data.io.dataset_dir(project)
    assert len(trials) == 1
    assert len(list(out.glob("fresh-*-trial-000"))) == 2


def test_null_options_do_not_turn_integers_into_floats(base, tmp_path):
    spec = write(
        tmp_path,
        "nulls.yaml",
        {"base": "base.yaml", "method": "grid", "space": {"data.max_cells": [None, 150]}},
    )
    best, trials = search.tune(spec, {"model.name": "mlp", "training.epochs": 2})
    assert best.data.max_cells in (None, 150)
    assert len(trials) == 2


def test_malformed_spec_is_a_config_error(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("runs: [unclosed")
    with pytest.raises(ConfigError, match="not valid YAML"):
        search.compare(path)


def test_resume_distinguishes_feature_counts_from_fractions(base, tmp_path):
    # One feature per split and all features per split compare equal as Python numbers.
    space = {"model.name": ["random_forest"], "random_forest.max_features": [1]}
    spec = {"base": base.name, "method": "grid", "space": space}
    path = write(tmp_path, "forest.yaml", spec)
    search.tune(path)
    space["random_forest.max_features"] = [1.0]
    write(tmp_path, path.name, spec)
    with pytest.raises(ConfigError, match="fresh"):
        search.tune(path)
    best, _ = search.tune(path, fresh=True)
    assert type(best.random_forest["max_features"]) is float


@pytest.mark.parametrize("change", ["space", "method", "settings", "split", "data"])
def test_resume_rejects_a_different_search(base, tmp_path, project, change):
    spec = {"base": base.name, "method": "grid", "space": {"model.name": ["logistic"]}}
    path = write(tmp_path, "choice.yaml", spec)
    search.tune(path)
    overrides = {}
    if change == "space":
        write(tmp_path, path.name, {**spec, "space": {"model.name": ["random_forest"]}})
    elif change == "method":
        write(tmp_path, path.name, {**spec, "method": "random", "n_trials": 1})
    elif change == "settings":
        overrides["seed"] = 81
    elif change == "split":
        split = clocksmith.data.io.dataset_dir(project) / "split.json"
        split.write_bytes(split.read_bytes() + b"\n")
    else:
        from tests.conftest import make_adata

        make_adata(seed=8).write_h5ad(project.data.file)
    with pytest.raises(ConfigError, match="fresh"):
        search.tune(path, overrides)


@pytest.mark.parametrize(
    "space",
    [
        {"data": [{"target": "genotype"}]},
        {"model.task": ["regression"]},
        {"holdout.group_by": ["sex"]},
    ],
)
def test_tuning_rejects_changes_to_the_question(base, tmp_path, space):
    path = write(tmp_path, "switch.yaml", {"base": base.name, "method": "grid", "space": space})
    with pytest.raises(ConfigError, match="fixed"):
        search.tune(path)


@pytest.mark.parametrize("method", ["random", "tpe"])
def test_extending_a_search_does_not_repeat_the_first_trial(base, tmp_path, method):
    spec = {
        "base": base.name,
        "method": method,
        "n_trials": 1,
        "space": {"mlp.dropout": {"low": 0.05, "high": 0.8}},
    }
    settings = {"model.name": "mlp", "training.epochs": 1}
    search.tune(write(tmp_path, "random.yaml", spec), settings)
    spec["n_trials"] = 2
    _, continued = search.tune(write(tmp_path, "random.yaml", spec), settings)
    _, single = search.tune(write(tmp_path, "single.yaml", spec), settings)
    assert continued["mlp.dropout"].nunique() == 2
    pd.testing.assert_series_equal(continued["mlp.dropout"], single["mlp.dropout"])
