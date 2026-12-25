# Python API

The examples use `import clocksmith as cs`. Everything on this page is
importable from `clocksmith` unless a longer path is shown.

## Grouped studies

Use `cs.prepare` to define the [cohort and sample IDs](../guide/your-data.md).
This example creates one profile per animal from the [quick start](../quickstart.md).

```python
import clocksmith as cs

cells = cs.datasets.synthetic()
study = cs.prepare(cells, age="age", sample="animal", units="months", layer="X").bulk()
options = dict(models=["ridge"], task="regression", folds=3, device="cpu", output="results/ridge")
```

| Goal | Python entry point |
|---|---|
| Preview the fits and inspect the splits | `plan = cs.plan(study, **options)`, then `plan.preview()` and `plan.folds` |
| Run that exact plan | `result = cs.run_plan(plan)` |
| Plan and run in one call | `result = study.benchmark(**options)` or `cs.benchmark(study, **options)` |
| Use a [study file](../guide/configuration.md#a-grouped-study) | `cs.read_plan("study.yaml")` returns a plan. `cs.run_study("study.yaml")` returns a benchmark. |

`Study.benchmark` and `cs.benchmark` accept the study options listed under
`cs.plan`. Set `task="regression"` for numeric ages or keep the default
`"classification"` for age groups.
`folds` accepts a count or lists of sample IDs. `seeds=3` requests three
fits per model per fold, while `seeds=[3]` requests one fit with seed 3.
Choose a separate `output` folder for each design.

`result.scores()` measures performance on held-out samples.
`result.predictions` contains one row per held-out cell or pooled profile.
`result.leaderboard()` ranks candidates on validation data. For a test
score per candidate, [compare fixed models](../guide/studies.md#compare-fixed-models).
See [grouped results](../guide/results.md#grouped-studies) for the saved tables.

```{eval-rst}
.. autofunction:: clocksmith.inspect_data
.. autofunction:: clocksmith.age_overlap
.. autofunction:: clocksmith.read_data
.. autofunction:: clocksmith.prepare
.. autoclass:: clocksmith.Study
   :members: bulk, retention, report, benchmark
.. autofunction:: clocksmith.pseudobulk
.. autofunction:: clocksmith.plan
.. autoclass:: clocksmith.Plan
   :members: preview, recipe
.. autofunction:: clocksmith.benchmark
.. autofunction:: clocksmith.compare_recipes
.. autoclass:: clocksmith.RecipeComparison
   :members: grid, explain
.. autoclass:: clocksmith.RecipeExplanations
   :members: stability, sensitivity
.. autofunction:: clocksmith.run_plan
.. autofunction:: clocksmith.read_plan
.. autofunction:: clocksmith.run_study
.. autofunction:: clocksmith.train_by
.. autoclass:: clocksmith.Benchmark
   :members: leaderboard, scores, report, best, panel_sensitivity
.. autofunction:: clocksmith.inner_folds
.. autoclass:: clocksmith.InnerFolds
   :members: split, save, load, order_stability
.. autofunction:: clocksmith.feature_support
.. autofunction:: clocksmith.metadata_controls
```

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

## Models and experiments

```{eval-rst}
.. autofunction:: clocksmith.catalog
.. autofunction:: clocksmith.gallery
.. autofunction:: clocksmith.cnn_settings
.. autofunction:: clocksmith.register_model
.. autofunction:: clocksmith.adapter
.. autofunction:: clocksmith.embedding_benchmark
.. autoclass:: clocksmith.EmbeddingResult
.. autofunction:: clocksmith.pooling_benchmark
.. autoclass:: clocksmith.PoolingResult
.. autofunction:: clocksmith.enrich
```

## Clock transfer and comparison

`clock = result.best()` loads a clock for [an independent cohort](../guide/transfer.md).
Use `clock.check_compatibility(...)` before `clock.validate(...)` and
`cs.compare_clocks` for [paired results](../guide/studies.md#compare-frozen-clocks).

```{eval-rst}
.. autofunction:: clocksmith.package_clock
.. autofunction:: clocksmith.load_pretrained
.. autofunction:: clocksmith.load_clock
.. autoclass:: clocksmith.Clock
   :members: describe, describe_markdown, check_compatibility, apply, predict, validate
.. autofunction:: clocksmith.import_predictions
.. autofunction:: clocksmith.ensemble
.. autofunction:: clocksmith.compare_clocks
.. autoclass:: clocksmith.TransferResult
   :members: value, scores, age_errors, calibration, prediction_intervals, compare, composition, publication_report
```
