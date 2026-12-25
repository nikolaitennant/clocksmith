# Python API

Everything on this page is importable from `clocksmith` unless a longer path
is shown.

## Configuration

```{eval-rst}
.. autofunction:: clocksmith.load_config

.. autoclass:: clocksmith.Config
   :members: from_dict, to_dict, with_overrides

.. autofunction:: clocksmith.config.preset_names
```

## Data

```{eval-rst}
.. autofunction:: clocksmith.datasets.synthetic

.. autofunction:: clocksmith.qc_cells

.. autofunction:: clocksmith.create_holdout

.. autofunction:: clocksmith.data.holdout.cell_groups

.. autoclass:: clocksmith.data.prepare.Preprocessor
   :members:
```

## Training and prediction

```{eval-rst}
.. autofunction:: clocksmith.train

.. autoclass:: clocksmith.TrainResult
   :members:

.. autofunction:: clocksmith.evaluate

.. autofunction:: clocksmith.predict

.. autofunction:: clocksmith.embedding_benchmark

.. autoclass:: clocksmith.EmbeddingResult

.. autofunction:: clocksmith.acceleration

.. autofunction:: clocksmith.calibrate

.. autoclass:: clocksmith.Calibration
   :members:

.. autofunction:: clocksmith.export_clock

.. autofunction:: clocksmith.fetch_clock

.. autofunction:: clocksmith.find_run

.. autofunction:: clocksmith.runs

.. autofunction:: clocksmith.load_run
```

## Networks

```{eval-rst}
.. autoclass:: clocksmith.models.networks.CNN

.. autoclass:: clocksmith.models.networks.GeneCNN

.. autoclass:: clocksmith.models.networks.MLP
```

## Checks and interpretation

```{eval-rst}
.. autofunction:: clocksmith.check

.. autoclass:: clocksmith.DataCheck

.. autofunction:: clocksmith.eda.confounders

.. autofunction:: clocksmith.batch_correction.batch_correct

.. autofunction:: clocksmith.interpret.explain

.. autofunction:: clocksmith.explain_replicates

.. autoclass:: clocksmith.ExplanationPanel

.. autofunction:: clocksmith.differential_expression

.. autofunction:: clocksmith.gene_importance

.. autofunction:: clocksmith.coefficient_coverage

.. autofunction:: clocksmith.gene_overlap

.. autofunction:: clocksmith.directional_overlap

.. autofunction:: clocksmith.read_gmt

.. autofunction:: clocksmith.compare_rankings

.. autofunction:: clocksmith.ranking_stability
.. autofunction:: clocksmith.ranking_sensitivity

.. autofunction:: clocksmith.age_trajectory
.. autoclass:: clocksmith.AgeTrajectory
   :members: leave_one_out
.. autofunction:: clocksmith.rank_gene_panels
.. autoclass:: clocksmith.RankedPanels
.. autofunction:: clocksmith.replicate_genes
.. autoclass:: clocksmith.GeneReplication
   :members: report

.. autofunction:: clocksmith.queue

.. autofunction:: clocksmith.search.compare

.. autofunction:: clocksmith.search.tune
```

## Errors

```{eval-rst}
.. autoexception:: clocksmith.ClocksmithError

.. autoexception:: clocksmith.ConfigError

.. autoexception:: clocksmith.DataError
```

## Grouped studies

See [the study guide](../guide/studies.md) for a complete experiment.

```{eval-rst}
.. autofunction:: clocksmith.inspect_data
.. autofunction:: clocksmith.age_overlap
.. autofunction:: clocksmith.read_data
.. autofunction:: clocksmith.prepare
.. autoclass:: clocksmith.Study
   :members: bulk, retention, report, benchmark
.. autofunction:: clocksmith.pseudobulk
.. autofunction:: clocksmith.plan
.. autofunction:: clocksmith.inner_folds
.. autoclass:: clocksmith.InnerFolds
   :members: split, save, load, order_stability
.. autofunction:: clocksmith.feature_support
.. autofunction:: clocksmith.metadata_controls
.. autoclass:: clocksmith.Plan
   :members: preview, recipe
.. autofunction:: clocksmith.benchmark
.. autofunction:: clocksmith.run_plan
.. autofunction:: clocksmith.read_plan
.. autofunction:: clocksmith.run_study
.. autofunction:: clocksmith.train_by
.. autoclass:: clocksmith.Benchmark
   :members: leaderboard, scores, report, best, panel_sensitivity
```

## Models and experiments

```{eval-rst}
.. autofunction:: clocksmith.catalog
.. autofunction:: clocksmith.gallery
.. autofunction:: clocksmith.cnn_settings
.. autofunction:: clocksmith.register_model
.. autofunction:: clocksmith.adapter
.. autofunction:: clocksmith.pooling_benchmark
.. autofunction:: clocksmith.package_clock
.. autofunction:: clocksmith.load_pretrained
.. autofunction:: clocksmith.load_clock
.. autoclass:: clocksmith.Clock
   :members: describe, check_compatibility, apply, predict, validate
.. autofunction:: clocksmith.import_predictions
.. autofunction:: clocksmith.ensemble
.. autofunction:: clocksmith.compare_clocks
.. autoclass:: clocksmith.TransferResult
   :members: scores, age_errors, calibration, prediction_intervals, compare, composition, publication_report
.. autofunction:: clocksmith.enrich
```
