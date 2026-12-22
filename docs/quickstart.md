# Quick start

The first example predicts age from one expression profile per animal. It runs on CPU with the [base installation](installation.md) and requires no download. For a version with a plot, [open the notebook](installation.md#optional-notebooks).

## Inspect a cohort

```python
import clocksmith as cs

cells = cs.datasets.synthetic()
print(cells.obs.groupby("age")["animal"].nunique())
study = cs.prepare(cells, age="age", sample="animal", units="months", layer="X")
print(study.retention().head())
```

The simulation contains six animals at each of three ages. Each animal contributes 24 cells. For your own counts, replace `cells` with an AnnData object or a path to an `.h5ad` file. Check the units, the raw count source and which column identifies a biological replicate. See [data checks](guide/checks.md) for duplicated profiles and possible confounding.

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

There is one held-out prediction per animal. The mean absolute error is in months. Open `results/quickstart/index.html` for the report. The simulated counts contain an age effect by design. For a real study, [review the sampling design](guide/studies.md) and [validate in a separate cohort](guide/transfer.md).

## Other workflows

The [single-run commands](guide/single-runs.md) describe cell-level splits for reproducing earlier experiments. Cells from the same sample can occur in both sets. Use grouped evaluation for questions about new animals or donors.
