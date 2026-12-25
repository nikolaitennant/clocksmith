"""clocksmith: build aging clocks from single-cell RNA-seq and check what they learned."""

import sys as _sys

from . import datasets
from ._version import __version__
from .accelerate import Calibration, acceleration, calibrate
from .batch_correction import frozen
from .clocks import export_clock, fetch_clock, pretrained
from .clocks.pretrained import load_pretrained, package_clock
from .config import Config, load_config
from .data.checks import DataCheck, check
from .data.holdout import create_holdout
from .data.quality import qc_cells
from .errors import ClocksmithError, ConfigError, DataError
from .genes import (
    coefficient_coverage,
    compare_rankings,
    contrasts,
    differential_expression,
    directional_overlap,
    gene_importance,
    gene_overlap,
    ranking_sensitivity,
    ranking_stability,
    read_gmt,
)
from .interpret import ExplanationPanel, explain_replicates
from .models.extensions import adapter, cnn_settings, register_model
from .pipeline import TrainResult, evaluate, find_run, load_run, plots, predict, train
from .results import runs
from .search import compare as queue
from .studies.analysis import enrich
from .studies.catalog import catalog, gallery, read_plan, run_study
from .studies.embeddings import EmbeddingResult, embedding_benchmark
from .studies.engine import Benchmark, benchmark, run_plan, train_by
from .studies.explanations import RecipeExplanations
from .studies.inputs import inspect_data, pseudobulk, read_data
from .studies.metadata import metadata_controls
from .studies.overlap import age_overlap
from .studies.plan import Plan, plan
from .studies.pooling import PoolingResult, pooling_benchmark
from .studies.recipes import RecipeComparison, compare_recipes
from .studies.replication import GeneReplication, RankedPanels, rank_gene_panels, replicate_genes
from .studies.study import Study, prepare
from .studies.support import feature_support
from .studies.trajectory import AgeTrajectory, age_trajectory
from .studies.transfer import (
    Clock,
    TransferResult,
    compare_clocks,
    ensemble,
    import_predictions,
    load_clock,
)
from .studies.tuning import InnerFolds, inner_folds

__all__ = [
    "AgeTrajectory",
    "Benchmark",
    "Calibration",
    "Clock",
    "ClocksmithError",
    "Config",
    "ConfigError",
    "DataCheck",
    "DataError",
    "EmbeddingResult",
    "ExplanationPanel",
    "GeneReplication",
    "InnerFolds",
    "Plan",
    "PoolingResult",
    "RankedPanels",
    "RecipeComparison",
    "RecipeExplanations",
    "Study",
    "TrainResult",
    "TransferResult",
    "__version__",
    "acceleration",
    "adapter",
    "age_overlap",
    "age_trajectory",
    "benchmark",
    "calibrate",
    "catalog",
    "check",
    "cnn_settings",
    "coefficient_coverage",
    "compare_clocks",
    "compare_rankings",
    "compare_recipes",
    "create_holdout",
    "datasets",
    "differential_expression",
    "directional_overlap",
    "embedding_benchmark",
    "enrich",
    "ensemble",
    "evaluate",
    "explain_replicates",
    "export_clock",
    "feature_support",
    "fetch_clock",
    "find_run",
    "gallery",
    "gene_importance",
    "gene_overlap",
    "import_predictions",
    "inner_folds",
    "inspect_data",
    "load_clock",
    "load_config",
    "load_pretrained",
    "load_run",
    "metadata_controls",
    "package_clock",
    "plan",
    "pooling_benchmark",
    "predict",
    "prepare",
    "pseudobulk",
    "qc_cells",
    "queue",
    "rank_gene_panels",
    "ranking_sensitivity",
    "ranking_stability",
    "read_data",
    "read_gmt",
    "read_plan",
    "register_model",
    "replicate_genes",
    "run_plan",
    "run_study",
    "runs",
    "train",
    "train_by",
]

# Existing notebooks may import these modules directly by their 0.5.0 paths.
_sys.modules[__name__ + ".contrasts"] = contrasts
_sys.modules[__name__ + ".frozen"] = frozen
_sys.modules[__name__ + ".plots"] = plots
_sys.modules[__name__ + ".pretrained"] = pretrained
