# Quick start

The first example predicts age from one expression profile per animal. It runs on a CPU with the [base installation](installation.md). The package generates the data locally.

```bash
clocksmith demo
```

Open `results/demo/index.html` to see how the clock compares with three simple controls. The Python steps below take you through the same study and save a separate report in `results/quickstart`. For a version with a plot, [open the notebook](installation.md#optional-notebooks).

## Inspect a cohort

```python
import clocksmith as cs

cells = cs.datasets.synthetic()
print(cells.obs.groupby("age")["animal"].nunique())
study = cs.prepare(cells, age="age", sample="animal", units="months", layer="X")
print(study.retention().head())
```

The simulation contains six animals at each of three ages. Each animal contributes 24 cells. For your own counts, replace `cells` with an AnnData object or a path to an `.h5ad` file. Check the units, the raw count source and which column identifies a biological replicate. See [data checks](guide/checks.md) for duplicated profiles and possible confounding.

Run `clocksmith inspect cells.h5ad` to list the available matrices. `X` is the
main matrix. `raw_present` refers to a separate AnnData `.raw` snapshot.
Check how the file was prepared before treating any matrix as raw counts.

## Hold out entire animals

```python
plan = cs.plan(
    study.bulk(), models=["ridge"], task="regression", folds=3,
    device="cpu", output="results/quickstart",
)
print(plan.preview())
```

`study.bulk()` sums counts within each animal. This gives one row per animal. In each of the three folds, the model trains without any cells from the animals in that test set.

## Read the predictions

```python
result = cs.run_plan(plan)
print(result.predictions[["animal", "age", "predicted"]].head())
print(result.scores()["unit_mae"])
```

There is one held-out prediction per animal. Open `results/quickstart/index.html`. The mean absolute error tells you how far the predictions missed the recorded ages, in months.

## Could sequencing depth explain the result?

If you saw a warning about sequencing depth, you noticed a feature of the simulation. Eight genes have an age effect built in. That also changes the total number of counts, so a model that knows only how much RNA was measured can already predict something about age.

Read **Simple controls** in the report or inspect the per-animal errors directly.

```python
import pandas as pd

controls = pd.read_csv("results/quickstart/controls.csv")
print(controls.groupby("control")["unit_mae"].mean())
```

Compare `depth` with `result.scores()["unit_mae"]`. Lower error is better.
In this example the clock missed by about 3.3 months on average.
**Total counts alone did better**, missing by about 2.4 months.
The training median and mean missed by about 7.0 and 7.3 months.
Your values can vary.

The depth model uses the logarithm of one plus the total count per animal.
Each fold centers and scales this feature using its training animals.
Without that step, the ridge penalty can flatten the predictions even
when counts closely track age. Here we built an age effect into the data,
yet the clock has given us little reason to prefer it over a single count.

For a real cohort, if depth does about as well as the clock, check how the samples were collected and sequenced before interpreting a gene list. Even a clear improvement needs [validation in a separate study](guide/transfer.md).

## Other workflows

The [single-run commands](guide/single-runs.md) describe cell-level splits for reproducing earlier experiments. Cells from the same sample can occur in both sets. Use grouped evaluation for questions about new animals or donors.
