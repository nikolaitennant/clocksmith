"""Typed configuration.

A run is described by a :class:`Config`, built from the packaged
``default.yaml``, optionally a user file layered on top, and optionally
dotted-key overrides layered on top of that::

    config = load_config("my.yaml", overrides={"model.name": "mlp"})

Unknown keys and values of the wrong kind raise :class:`ConfigError` naming
the offending key, so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

import dataclasses
import re
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Literal, Self, TypeVar

import numpy as np
import yaml

from .errors import ConfigError

Task = Literal["classification", "regression"]
ModelName = Literal[
    "cnn",
    "gene_cnn",
    "mlp",
    "gated_mlp",
    "linear",
    "logistic",
    "random_forest",
    "xgboost",
    "ridge",
    "lasso",
    "elastic_net",
    "ordinal",
    "custom",
    "custom_torch",
]
Activation = Literal["relu", "gelu", "elu", "selu", "tanh", "sigmoid"]
_T = TypeVar("_T")

NEURAL_MODELS: frozenset[str] = frozenset({"cnn", "gene_cnn", "mlp", "gated_mlp", "custom_torch"})


def _at_least_one(section: str, config: Any, *names: str) -> None:
    """Reject counts below one; ``None`` means the setting is switched off."""
    for name in names:
        value = getattr(config, name)
        if value is not None and value < 1:
            raise ConfigError(f"{section}.{name} must be at least 1, got {value}")


def _one_per_block(section: str, config: Any, *names: str) -> None:
    """Require one entry per convolution block in each of ``names``."""
    blocks = len(config.filters)
    for name in names:
        if len(getattr(config, name)) != blocks:
            raise ConfigError(
                f"{section}.{name} has {len(getattr(config, name))} entries but "
                f"{section}.filters defines {blocks} blocks; give one per block"
            )


def _is_probability(where: str, value: float) -> None:
    if not 0 <= value < 1:
        raise ConfigError(f"{where} must be at least 0 and below 1, got {value}")


@dataclass(frozen=True)
class SplitConfig:
    """How cells are assigned to training and evaluation."""

    method: Literal["holdout", "column"] = "holdout"
    column: str | None = None
    train: tuple[str, ...] = ()
    test: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.method == "column" and not (self.column and self.train and self.test):
            raise ConfigError(
                "data.split: method 'column' needs 'column', 'train' and 'test' to be set"
            )


@dataclass(frozen=True)
class DataConfig:
    """Which file and which cells a run uses."""

    file: Path | None = None
    name: str | None = None
    layer: str | None = None
    target: str = "age"
    sex: Literal["all", "male", "female"] = "all"
    include_mixed_sex: bool = True
    cell_type: str = "all"
    cell_type_column: str = "afca_annotation_broad"
    batch_corrected: bool = False
    where: dict[str, Any] = field(default_factory=dict)
    max_cells: int | None = None
    max_genes: int | None = None
    split: SplitConfig = field(default_factory=SplitConfig)

    def __post_init__(self) -> None:
        _at_least_one("data", self, "max_cells", "max_genes")
        where = {}
        for column, allowed in self.where.items():
            values = allowed if isinstance(allowed, list | tuple) else [allowed]
            if not values or any(isinstance(value, dict | list | tuple) for value in values):
                raise ConfigError(f"data.where.{column}: expected a value or a list of values")
            # Lists of strings, so that 30 and "30" select the same cells.
            where[column] = [str(value) for value in values]
        object.__setattr__(self, "where", where)


def _check_pattern(name: str, pattern: str) -> None:
    try:
        n_groups = re.compile(pattern).groups
    except re.error as error:
        raise ConfigError(f"{name} is not a regular expression: {error}") from error
    if not n_groups:
        raise ConfigError(
            f"{name} needs parentheses around the part of the "
            f"cell name that names the group, got {pattern!r}"
        )


@dataclass(frozen=True)
class HoldoutConfig:
    """Which cells are held out for evaluation, chosen once per dataset."""

    n_cells: int | float = 5000
    stratify_by: tuple[str, ...] | None = None
    group_by: str | None = None
    group_pattern: str | None = None
    test_groups: tuple[str, ...] = ()
    validation_groups: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        count = type(self.n_cells) is int and self.n_cells >= 1
        fraction = isinstance(self.n_cells, float) and 0 < self.n_cells < 1
        if not (count or fraction):
            raise ConfigError("holdout.n_cells must be a positive integer or a fraction in (0, 1)")
        if self.stratify_by is not None and not self.stratify_by:
            raise ConfigError("holdout.stratify_by must name at least one column")
        if self.test_groups or self.validation_groups:
            if not (self.group_by and self.test_groups and self.validation_groups):
                raise ConfigError(
                    "Explicit folds need holdout.group_by, test_groups and validation_groups"
                )
            names = self.test_groups + self.validation_groups
            if len(set(names)) != len(names) or any(not name.strip() for name in names):
                raise ConfigError(
                    "Test and validation groups must be nonempty, unique and disjoint"
                )
        if self.group_pattern is None:
            return
        if self.group_by is None:
            raise ConfigError(
                "holdout.group_pattern is set, but holdout.group_by does not name "
                "the column it should fill"
            )
        _check_pattern("holdout.group_pattern", self.group_pattern)


@dataclass(frozen=True)
class BatchCorrectionConfig:
    """Settings for ``clocksmith batch-correct``, which trains an scVI model."""

    batch_column: str = "dataset"
    portable: bool = True
    n_latent: int = 25
    n_hidden: int = 256
    n_layers: int = 2
    dropout: float = 0.15
    max_epochs: int | None = None
    library_size: float = 1e4


@dataclass(frozen=True)
class GeneConfig:
    """Gene filters; see :func:`clocksmith.data.genes.select_genes`."""

    remove_sex: bool = False
    remove_autosomal: bool = False
    remove_unaccounted: bool = False
    only_lnc: bool = False
    remove_lnc: bool = False
    balance_autosomal_to_sex: bool = False
    balance_non_lnc_to_lnc: bool = False
    shuffle: bool = False
    highly_variable: int | None = None
    sex_genes: Path | None = None
    autosomal_genes: Path | None = None
    annotation: str | None = None
    types: tuple[str, ...] = ()
    include: tuple[str, ...] = ()
    version: str | None = None
    shuffle_seed: int | None = None

    def __post_init__(self) -> None:
        _at_least_one("genes", self, "highly_variable")
        self._check_panel()
        # A balancing filter chooses the genes itself, so nothing else can apply.
        balancing = [
            name
            for name in ("balance_autosomal_to_sex", "balance_non_lnc_to_lnc")
            if getattr(self, name)
        ]
        removing = [
            name
            for name in (
                "remove_sex",
                "remove_autosomal",
                "remove_unaccounted",
                "only_lnc",
                "remove_lnc",
            )
            if getattr(self, name)
        ]
        if len(balancing) > 1 or (balancing and removing):
            first, *others = balancing + removing
            raise ConfigError(
                f"genes.{first} samples its own set of genes, so it cannot be combined "
                f"with {', '.join(f'genes.{name}' for name in others)}"
            )

    def _check_panel(self) -> None:
        if self.shuffle_seed is not None and (not self.shuffle or self.shuffle_seed < 0):
            raise ConfigError("genes.shuffle_seed requires shuffle=true and a nonnegative seed")
        if bool(self.annotation) != bool(self.types) or (self.annotation and self.include):
            raise ConfigError("Choose genes.annotation with genes.types or genes.include alone")
        if not (self.types or self.include):
            if self.version is not None or self.annotation is not None:
                raise ConfigError("Specify genes.types or genes.include for a versioned panel")
            return
        if not self.version or not self.version.strip():
            raise ConfigError("Specify genes.version for the annotation or gene list")
        terms = self.include or self.types
        if len(set(terms)) != len(terms) or any(not s or s != s.strip() for s in terms):
            raise ConfigError("Gene IDs and types must be unique, nonempty and trimmed")
        if any(
            (
                self.only_lnc,
                self.remove_lnc,
                self.balance_non_lnc_to_lnc,
                self.balance_autosomal_to_sex,
            )
        ):
            raise ConfigError(
                "Use a versioned gene panel separately from prefix or balance filters"
            )

    @property
    def needed_gene_lists(self) -> frozenset[str]:
        """Which chromosome gene lists the enabled filters refer to.

        ``"sex"``, ``"autosomal"``, both or neither: a filter that uses one
        list does not require the other.
        """
        needed: set[str] = set()
        if self.remove_sex:
            needed.add("sex")
        if self.remove_autosomal:
            needed.add("autosomal")
        if self.remove_unaccounted or self.balance_autosomal_to_sex:
            needed |= {"sex", "autosomal"}
        return frozenset(needed)

    @property
    def needs_gene_lists(self) -> bool:
        """Whether any enabled filter refers to the chromosome gene lists."""
        return bool(self.needed_gene_lists)


@dataclass(frozen=True)
class ModelConfig:
    """Which model to train and for which task."""

    name: ModelName = "cnn"
    task: Task = "classification"
    adapter: str | None = None
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.name == "linear" and self.task != "regression":
            raise ConfigError(
                "For ordinary least squares set task='regression'. "
                "Use 'logistic' to classify age groups."
            )
        if self.name == "linear" and self.options:
            raise ConfigError("Use 'linear' without model.options or choose a regularized model.")
        if self.name == "ordinal" and self.task != "classification":
            raise ConfigError("Ordinal models need ordered numerical classes")
        if (self.name in ("custom", "custom_torch")) != bool(self.adapter):
            raise ConfigError("Only custom models require a registered model.adapter name")

    @property
    def is_neural(self) -> bool:
        """Whether the model is trained by gradient descent in PyTorch."""
        return self.name in NEURAL_MODELS


@dataclass(frozen=True)
class TrainingConfig:
    """Optimisation settings for the neural networks, and the validation split."""

    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-3
    patience: int = 8
    validation_fraction: float = 0.2

    def __post_init__(self) -> None:
        _at_least_one("training", self, "epochs", "batch_size", "patience")
        if self.learning_rate <= 0:
            raise ConfigError("training.learning_rate must be greater than 0")
        if not 0 < self.validation_fraction < 1:
            raise ConfigError("training.validation_fraction must be between 0 and 1")


@dataclass(frozen=True)
class CNNConfig:
    """Architecture of :class:`clocksmith.models.networks.CNN`."""

    filters: tuple[int, ...] = (32,)
    kernel_sizes: tuple[int, ...] = (3,)
    strides: tuple[int, ...] = (1,)
    paddings: tuple[Literal["same", "valid"], ...] = ("same",)
    pool_sizes: tuple[int | None, ...] = (2,)
    pool_strides: tuple[int | None, ...] = (2,)
    dense_units: tuple[int, ...] = (128,)
    dropout: float = 0.5
    activation: Activation = "relu"

    def __post_init__(self) -> None:
        _is_probability("cnn.dropout", self.dropout)
        _one_per_block(
            "cnn", self, "kernel_sizes", "strides", "paddings", "pool_sizes", "pool_strides"
        )
        for padding, kernel, stride in zip(
            self.paddings, self.kernel_sizes, self.strides, strict=True
        ):
            # Each cell enters as a sequence of length one, with genes as channels.
            if padding == "valid" and kernel != 1:
                raise ConfigError(
                    "cnn.paddings: 'valid' padding needs a kernel size of 1, because each "
                    "cell is a sequence of length one; use 'same' for larger kernels"
                )
            if padding == "same" and stride != 1:
                raise ConfigError("cnn.strides: 'same' padding needs a stride of 1")


@dataclass(frozen=True)
class GeneCNNConfig:
    """Architecture of :class:`clocksmith.models.networks.GeneCNN`."""

    filters: tuple[int, ...] = (16, 32, 64)
    kernel_sizes: tuple[int, ...] = (9, 9, 9)
    pool_sizes: tuple[int, ...] = (4, 4, 4)
    dense_units: tuple[int, ...] = (128,)
    dropout: float = 0.5
    activation: Activation = "relu"

    def __post_init__(self) -> None:
        _is_probability("gene_cnn.dropout", self.dropout)
        _one_per_block("gene_cnn", self, "kernel_sizes", "pool_sizes")


@dataclass(frozen=True)
class MLPConfig:
    """Architecture of :class:`clocksmith.models.networks.MLP`."""

    hidden_layers: tuple[int, ...] = (512, 256, 128)
    dropout: float = 0.2
    activation: Activation = "relu"

    def __post_init__(self) -> None:
        _is_probability("mlp.dropout", self.dropout)


@dataclass(frozen=True)
class EvaluationConfig:
    """What evaluation computes and writes besides the scores."""

    baselines: bool = True
    plots: bool = True
    shap: bool = False
    shap_background: int = 100
    shap_cells: int = 500
    group_by: tuple[str, ...] = ()
    library_pattern: str | None = None

    def __post_init__(self) -> None:
        _at_least_one("evaluation", self, "shap_background", "shap_cells")
        if self.library_pattern is not None:
            _check_pattern("evaluation.library_pattern", self.library_pattern)


@dataclass(frozen=True)
class OutputConfig:
    """Where run directories are created."""

    root: Path = Path("results")


@dataclass(frozen=True)
class Config:
    """Everything needed to reproduce a run."""

    seed: int = 42
    device: str = "auto"
    data: DataConfig = field(default_factory=DataConfig)
    holdout: HoldoutConfig = field(default_factory=HoldoutConfig)
    batch_correction: BatchCorrectionConfig = field(default_factory=BatchCorrectionConfig)
    genes: GeneConfig = field(default_factory=GeneConfig)
    normalize: bool = False
    target_sum: float | None = None
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    cnn: CNNConfig = field(default_factory=CNNConfig)
    gene_cnn: GeneCNNConfig = field(default_factory=GeneCNNConfig)
    mlp: MLPConfig = field(default_factory=MLPConfig)
    logistic: dict[str, Any] = field(default_factory=lambda: {"max_iter": 1000, "C": 1.0})
    random_forest: dict[str, Any] = field(
        default_factory=lambda: {"n_estimators": 100, "n_jobs": -1}
    )
    xgboost: dict[str, Any] = field(
        default_factory=lambda: {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        }
    )
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def __post_init__(self) -> None:
        if self.model.name == "gated_mlp":
            widths = self.mlp.hidden_layers
            if not widths or min(widths) < 1 or widths[0] % 2:
                raise ConfigError(
                    "gated_mlp needs positive mlp.hidden_layers with an even first width"
                )
        if self.target_sum is not None and (
            not np.isfinite(self.target_sum) or self.target_sum <= 0 or self.data.batch_corrected
        ):
            raise ConfigError("target_sum requires a positive finite scale and uncorrected counts")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> Self:
        """Build a validated config from nested plain values."""
        return _build(cls, values, "")

    def to_dict(self) -> dict[str, Any]:
        """Return a plain, YAML- and JSON-serialisable copy."""
        plain: dict[str, Any] = _plain(dataclasses.asdict(self))
        return plain

    def with_overrides(self, overrides: Mapping[str, Any]) -> Self:
        """Return a copy with settings replaced, e.g. ``{"model.name": "mlp"}``.

        Keys may be dotted paths to one setting or name a whole section, in
        which case the mapping given is merged into it.
        """
        values = self.to_dict()
        for dotted, value in overrides.items():
            *parents, leaf = dotted.split(".")
            section = values
            for key in parents:
                section = section.setdefault(key, {})
                if not isinstance(section, dict):
                    raise ConfigError(f"{dotted}: '{key}' is not a section")
            if isinstance(value, Mapping) and isinstance(section.get(leaf), dict):
                # A section given as a mapping updates the keys it names and
                # leaves the rest, exactly as a config file would.
                section[leaf] = _merge(section[leaf], value)
            else:
                section[leaf] = value
        return type(self).from_dict(values)


def default_config_text() -> str:
    """Return the packaged ``default.yaml``, comments included."""
    return resources.files("clocksmith").joinpath("default.yaml").read_text(encoding="utf-8")


def preset_names() -> list[str]:
    """Names of the packaged presets, e.g. ``["timeflies"]``."""
    files = resources.files("clocksmith").joinpath("presets").iterdir()
    return sorted(file.name.removesuffix(".yaml") for file in files if file.name.endswith(".yaml"))


def preset_text(name: str) -> str:
    """Return a packaged preset as YAML text, comments included."""
    if name not in preset_names():
        raise ConfigError(f"Unknown preset '{name}'. Available: {', '.join(preset_names())}")
    file = resources.files("clocksmith").joinpath("presets", f"{name}.yaml")
    return file.read_text(encoding="utf-8")


def load_config(
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    *,
    preset: str | None = None,
) -> Config:
    """Load a configuration.

    Settings are layered: the packaged defaults, then the file, then the
    preset, then the overrides. A preset is named at the point of use, so it
    wins over the file, which usually describes the project and its data.

    Parameters
    ----------
    path
        A YAML file whose keys replace the packaged defaults. ``None`` uses the
        defaults alone.
    overrides
        Dotted keys applied last, e.g. ``{"training.epochs": 5}``.
    preset
        A packaged set of settings to start from; ``"timeflies"`` gives the model
        and training settings of the publication.
    """
    values = yaml.safe_load(default_config_text())
    if path is not None:
        try:
            text = Path(path).read_text(encoding="utf-8")
        except OSError as error:
            raise ConfigError(f"Cannot read config file {path}: {error.strerror}") from error
        try:
            user = yaml.safe_load(text) or {}
        except yaml.YAMLError as error:
            raise ConfigError(f"{path} is not valid YAML: {error}") from error
        if not isinstance(user, dict):
            raise ConfigError(f"{path}: expected a mapping at the top level")
        values = _merge(values, user)
    if preset is not None:
        values = _merge(values, yaml.safe_load(preset_text(preset)))
    config = Config.from_dict(values)
    return config.with_overrides(overrides) if overrides else config


def _merge(base: dict[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    return value


def _build(cls: type[_T], values: Any, where: str) -> _T:
    """Construct dataclass ``cls`` from a mapping, validating keys and types."""
    if not isinstance(values, Mapping):
        raise ConfigError(f"{where or 'config'}: expected a section, got {values!r}")
    hints = typing.get_type_hints(cls)
    unknown = sorted(set(values) - set(hints))
    if unknown:
        prefix = f"{where}." if where else ""
        raise ConfigError(
            f"Unknown config key '{prefix}{unknown[0]}'. "
            f"Valid keys here: {', '.join(sorted(hints))}"
        )
    kwargs = {
        key: _coerce(value, hints[key], f"{where}.{key}" if where else key)
        for key, value in values.items()
    }
    return cls(**kwargs)


def _coerce(value: Any, hint: Any, where: str) -> Any:
    """Check ``value`` against a type hint, converting lists and paths."""
    origin = typing.get_origin(hint)
    if isinstance(hint, type) and dataclasses.is_dataclass(hint):
        return _build(hint, value, where)
    if hint == int | float:
        # Preserve the distinction between an absolute count and a fraction.
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, int | float) and not isinstance(value, bool):
            return value
        raise ConfigError(f"{where}: expected a count or fraction, got {value!r}")
    if origin in (typing.Union, types.UnionType):
        if value is None:
            return None
        (inner,) = (option for option in typing.get_args(hint) if option is not type(None))
        return _coerce(value, inner, where)
    if origin is Literal:
        choices = typing.get_args(hint)
        if value not in choices:
            raise ConfigError(f"{where}: {value!r} is not one of {', '.join(map(repr, choices))}")
        return value
    if origin is tuple:
        if not isinstance(value, list | tuple):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        (inner, _) = typing.get_args(hint)
        return tuple(_coerce(item, inner, f"{where}[{i}]") for i, item in enumerate(value))
    if origin is dict:
        if not isinstance(value, Mapping):
            raise ConfigError(f"{where}: expected a section, got {value!r}")
        return dict(value)
    return _coerce_scalar(value, hint, where)


def _coerce_scalar(value: Any, hint: type, where: str) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    is_number = isinstance(value, int | float) and not isinstance(value, bool)
    if hint is Path and isinstance(value, str | Path):
        return Path(value)
    if hint is float and is_number:
        return float(value)
    if hint is str and is_number:
        # YAML reads a bare 5 as a number; class labels and names are strings.
        return str(value)
    if not isinstance(value, hint) or (hint is int and isinstance(value, bool)):
        raise ConfigError(f"{where}: expected {hint.__name__}, got {value!r}")
    return value
