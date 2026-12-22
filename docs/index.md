# Clocksmith

Clocksmith is a Python toolkit for building, interpreting and testing aging clocks from single-cell and single-nucleus RNA sequencing data. It works with AnnData objects and `.h5ad` files.

[Installation](installation.md) · [Quick start](quickstart.md) · [Notebooks](notebooks.md) · [Python API](reference/api.md) · [Command line](reference/cli.md)

## Can a clock predict the age of a new animal?

Start with 432 cells from 18 simulated animals. Pool the counts for each animal, then hold out whole animals in three folds. Every animal gets one prediction from a model that has never seen its cells.

```python
import clocksmith as cs

cells = cs.datasets.synthetic()
study = cs.prepare(
    cells, age="age", sample="animal", units="months", layer="X"
)
plan = cs.plan(
    study.bulk(), models=["ridge"], task="regression",
    folds=3, device="cpu", output="results/quickstart",
)
print(plan.preview())
result = cs.run_plan(plan)
print(result.predictions[["animal", "age", "predicted"]].head())
```

Open `results/quickstart/index.html` to see the errors in months. The [walkthrough](quickstart.md) explains each step and how to substitute your own data.

## Plan a study

| Question | Start here |
|---|---|
| Do my counts and sample labels make sense? | [Inspect your data](guide/your-data.md) and [check for confounding](guide/checks.md) |
| Which model works on unseen donors? | [Set up a grouped comparison](guide/studies.md) and [choose models](guide/models.md) |
| Which genes drive the predictions? | [Compare gene rankings across fits](guide/evaluation.md) |
| Does the clock transfer to a new dataset? | [Freeze a clock and validate it](guide/transfer.md) |
| How do I interpret a shift in predicted age? | [Match controls and assess calibration](guide/acceleration.md) |

## TimeFlies and the clock collection

[TimeFlies](timeflies.md) is the fly-head clock described by [Tennant, Pavuluri and colleagues](https://doi.org/10.1038/s41598-026-48613-0). Its model card explains how the original TensorFlow study relates to the Clocksmith implementation. The [collection](guide/collection.md) covers six example study designs across flies, worms, mice and naked mole-rats.

[Get the source on GitHub](https://github.com/nikolaitennant/clocksmith) · [Open the quickstart notebook](https://github.com/nikolaitennant/clocksmith/blob/main/examples/quickstart.ipynb) · [Original TimeFlies code](https://github.com/rsinghlab/TimeFlies)

```{toctree}
:caption: Getting started
:hidden:
:maxdepth: 1

installation
quickstart
notebooks
guide/your-data
```

```{toctree}
:caption: Designing a study
:hidden:
:maxdepth: 1

Data and splits <guide/data>
Grouped evaluation <guide/studies>
Models <guide/models>
Quality checks and controls <guide/checks>
Metrics and gene rankings <guide/evaluation>
Gene replication <guide/replication>
External validation <guide/transfer>
Age acceleration <guide/acceleration>
```

```{toctree}
:caption: Clock collection
:hidden:
:maxdepth: 1

TimeFlies <timeflies>
Six example recipes <guide/collection>
```

```{toctree}
:caption: Running experiments
:hidden:
:maxdepth: 1

guide/configuration
guide/single-runs
Queues and tuning <guide/experiments>
guide/results
```

```{toctree}
:caption: Reference
:hidden:
:maxdepth: 1

reference/api
reference/cli
changelog
```
