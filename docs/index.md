# Clocksmith

Build an aging clock from single-cell or single-nucleus RNA sequencing data, test it on new donors and find out which genes influenced its predictions.

[Install](installation.md) · [Notebooks](notebooks.md) · [Use your own data](guide/your-data.md)

## Can a clock predict the age of a new animal?

This example uses 432 cells from 18 simulated animals. It sums the counts for each animal and fits a ridge regression model. Each animal gets one prediction from a model trained without any of its cells.

```python
import clocksmith as cs

cells = cs.datasets.synthetic()
study = cs.prepare(
    cells, age="age", sample="animal",
    units="months", layer="X",
)
plan = cs.plan(
    study.bulk(), models=["ridge"],
    task="regression", folds=3,
    device="cpu",
    output="results/quickstart",
)
result = cs.run_plan(plan)
print(result.scores()["unit_mae"])
```

The number you get is the mean absolute error in months. In `results/quickstart/index.html`, look under **Simple controls**. How well could you predict age from sequencing depth alone? [Read the results](quickstart.md#could-sequencing-depth-explain-the-result).

## What does an age prediction mean?

Two mice are both 18 months old. The clock puts one at 15 months and the other at 21. Is that ordinary error, a difference in sequencing, or something worth investigating? [See what to check](purpose.md), with an example from TimeFlies.

## Plan a study

| Question | Start here |
|---|---|
| Do my counts and sample labels make sense? | [Inspect your data](guide/your-data.md) and [check for confounding](guide/checks.md) |
| Which model works on unseen donors? | [Set up a grouped comparison](guide/studies.md) and [choose models](guide/models.md) |
| Which genes drive the predictions? | [Compare gene rankings across fits](guide/evaluation.md) |
| Do the same genes change with age in another study? | [Test a gene list in a second cohort](guide/replication.md) |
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
What a clock can tell you <purpose>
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
