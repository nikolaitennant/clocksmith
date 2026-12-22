import dataclasses
from pathlib import Path

import pytest
import yaml

from clocksmith.config import Config, default_config_text, load_config
from clocksmith.errors import ConfigError


def test_packaged_defaults_match_the_dataclass_defaults():
    """default.yaml documents the defaults; it must not drift from the code."""
    assert load_config() == Config()


def test_every_config_key_is_documented_in_default_yaml():
    documented = yaml.safe_load(default_config_text())

    def keys(value, prefix=""):
        if dataclasses.is_dataclass(value):
            for f in dataclasses.fields(value):
                yield from keys(getattr(value, f.name), f"{prefix}{f.name}.")
        else:
            yield prefix.rstrip(".")

    for dotted in keys(Config()):
        section = documented
        for part in dotted.split("."):
            assert part in section, f"{dotted} is missing from default.yaml"
            section = section[part]


def test_user_file_overrides_only_what_it_sets(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("model:\n  name: mlp\ntraining:\n  epochs: 3\n")

    config = load_config(path)

    assert config.model.name == "mlp"
    assert config.model.task == "classification"
    assert config.training.epochs == 3
    assert config.training.batch_size == 32


def test_overrides_apply_after_the_file(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("training:\n  epochs: 3\n")

    config = load_config(path, overrides={"training.epochs": 7, "data.sex": "male"})

    assert config.training.epochs == 7
    assert config.data.sex == "male"


def test_unknown_key_is_rejected_with_its_full_path(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("training:\n  epoch: 3\n")

    with pytest.raises(ConfigError, match=r"'training\.epoch'.*epochs"):
        load_config(path)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"model.name": "transformer"}, r"model\.name.*'cnn'"),
        ({"training.epochs": "many"}, r"training\.epochs: expected int"),
        ({"training.epochs": True}, r"training\.epochs: expected int"),
        ({"cnn.filters": 32}, r"cnn\.filters: expected a list"),
        ({"seed": None}, r"seed: expected int, got None"),
        ({"training.validation_fraction": 1.5}, "between 0 and 1"),
        ({"data.split.method": "column"}, "needs 'column', 'train' and 'test'"),
    ],
)
def test_invalid_values_are_rejected(override, message):
    with pytest.raises(ConfigError, match=message):
        load_config(overrides=override)


def test_missing_file_raises_config_error(tmp_path):
    with pytest.raises(ConfigError, match="Cannot read config file"):
        load_config(tmp_path / "nope.yaml")


def test_yaml_numbers_become_strings_where_labels_are_expected():
    config = load_config(
        overrides={
            "data.split": {
                "method": "column",
                "column": "age",
                "train": [5],
                "test": [70],
            }
        }
    )
    assert config.data.split.train == ("5",)
    assert config.data.split.test == ("70",)


def test_round_trips_through_plain_dict():
    config = load_config(overrides={"data.file": "somewhere.h5ad", "xgboost": {"max_depth": 3}})
    plain = config.to_dict()

    assert plain["data"]["file"] == "somewhere.h5ad"
    assert yaml.safe_load(yaml.safe_dump(plain)) == plain
    assert Config.from_dict(plain) == config


def test_results_go_to_a_folder_named_after_the_data_unless_named():
    from clocksmith.data import io

    config = load_config(overrides={"data.file": "data/fly head.h5ad", "output.root": "out"})
    assert io.dataset_dir(config) == Path("out/fly_head")
    assert io.dataset_dir(config.with_overrides({"data.name": "aging"})) == Path("out/aging")


def test_a_section_given_as_a_mapping_is_merged_not_replaced():
    config = load_config(overrides={"model.task": "regression"})
    assert config.with_overrides({"model": {"name": "mlp"}}).model.task == "regression"

    tuned = load_config(overrides={"xgboost": {"max_depth": 3}})
    assert tuned.xgboost["max_depth"] == 3
    assert tuned.xgboost["n_estimators"] == 100


def test_numpy_scalars_are_accepted():
    import numpy as np

    config = load_config(
        overrides={"training.epochs": np.int64(5), "cnn.dropout": np.float32(0.25)}
    )
    assert config.training.epochs == 5
    assert type(config.training.epochs) is int
    assert config.cnn.dropout == 0.25


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"training.batch_size": 0}, r"training\.batch_size must be at least 1"),
        ({"training.epochs": -3}, r"training\.epochs must be at least 1"),
        ({"training.learning_rate": 0}, "learning_rate must be greater than 0"),
        ({"cnn.dropout": 7}, r"cnn\.dropout must be at least 0 and below 1"),
        ({"data.max_cells": -5}, r"data\.max_cells must be at least 1"),
        ({"holdout.stratify_by": []}, "at least one column"),
    ],
)
def test_out_of_range_values_are_rejected(override, message):
    with pytest.raises(ConfigError, match=message):
        load_config(overrides=override)


def test_malformed_yaml_is_a_config_error(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("training: [unclosed")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(path)


def test_group_pattern_needs_a_column_to_fill():
    with pytest.raises(ConfigError, match=r"holdout\.group_pattern.*holdout\.group_by"):
        load_config(overrides={"holdout.group_pattern": "_(.+)$"})


@pytest.mark.parametrize("pattern", ["_(.+", "_.+$"])
def test_group_pattern_must_be_a_regular_expression_with_a_group(pattern):
    with pytest.raises(ConfigError, match=r"holdout\.group_pattern"):
        load_config(overrides={"holdout.group_by": "library", "holdout.group_pattern": pattern})


def test_timeflies_preset_holds_the_published_settings():
    config = load_config(preset="timeflies")

    assert config.model.name == "cnn"
    assert config.cnn.filters == (32, 64, 128)
    assert config.cnn.dense_units == (128, 64)
    assert config.cnn.dropout == 0.5
    assert config.training.epochs == 15
    assert config.training.batch_size == 250
    assert config.training.patience == 3
    assert config.holdout.n_cells == 0.1
    assert config.training.validation_fraction == 1 / 9
    assert config.training.learning_rate == 0.001
    assert config.normalize is False


@pytest.mark.parametrize("value", [0, -1, -0.1, 1.0, 1.5, float("nan"), True, "0.1", None])
def test_holdout_size_rejects_invalid_counts_and_fractions(value):
    with pytest.raises(ConfigError, match=r"holdout.n_cells"):
        load_config(overrides={"holdout.n_cells": value})


def test_a_preset_applies_on_top_of_a_file_and_overrides_on_top_of_both(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("seed: 7\ntraining:\n  epochs: 3\n  batch_size: 8\n")

    config = load_config(path, overrides={"training.batch_size": 64}, preset="timeflies")

    assert config.seed == 7
    assert config.training.epochs == 15
    assert config.training.batch_size == 64


def test_a_preset_is_not_cancelled_by_a_file_that_spells_out_the_defaults(tmp_path):
    path = tmp_path / "clocksmith.yaml"
    path.write_text(default_config_text())

    assert load_config(path, preset="timeflies") == load_config(preset="timeflies")


def test_unknown_preset_lists_the_real_ones():
    with pytest.raises(ConfigError, match=r"'timeflys'.*timeflies"):
        load_config(preset="timeflys")


@pytest.mark.parametrize("other", ["only_lnc", "remove_lnc", "remove_sex", "remove_unaccounted"])
def test_gene_balancing_cannot_be_combined_with_removal_filters(other):
    with pytest.raises(ConfigError, match=rf"balance_autosomal_to_sex.*{other}"):
        load_config(overrides={"genes.balance_autosomal_to_sex": True, f"genes.{other}": True})


def test_the_two_balancing_filters_exclude_each_other():
    with pytest.raises(ConfigError, match="balance_non_lnc_to_lnc"):
        load_config(
            overrides={
                "genes.balance_autosomal_to_sex": True,
                "genes.balance_non_lnc_to_lnc": True,
            }
        )


@pytest.mark.parametrize("section", ["cnn", "gene_cnn", "mlp"])
def test_an_unknown_activation_names_the_key_and_the_choices(section):
    with pytest.raises(ConfigError, match=rf"{section}\.activation.*'relu'"):
        load_config(overrides={f"{section}.activation": "swish"})


def test_cnn_blocks_need_one_entry_each():
    with pytest.raises(ConfigError, match=r"cnn\.kernel_sizes.*2 blocks"):
        load_config(overrides={"cnn.filters": [8, 16], "cnn.kernel_sizes": [3]})


def test_valid_padding_needs_a_kernel_of_one():
    with pytest.raises(ConfigError, match=r"cnn\.paddings.*kernel"):
        load_config(overrides={"cnn.paddings": ["valid"]})
    config = load_config(overrides={"cnn.paddings": ["valid"], "cnn.kernel_sizes": [1]})
    assert config.cnn.paddings == ("valid",)


def test_gene_cnn_blocks_need_one_entry_each():
    with pytest.raises(ConfigError, match=r"gene_cnn\.pool_sizes"):
        load_config(overrides={"gene_cnn.pool_sizes": [4]})
