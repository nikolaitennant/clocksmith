# Single-run commands

These commands reproduce cell-level workflows. A test cell can come from an animal seen during training. Use the [grouped quickstart](../quickstart.md) for new-animal prediction.

## 1. Point at your data

clocksmith reads one AnnData (`.h5ad`) file with raw counts and a column to
predict, `age` by default. Keep the file wherever you like.

```python
import clocksmith

run = clocksmith.train("drosophila_head_aging.h5ad", target="age")
```

```bash
clocksmith train drosophila_head_aging.h5ad --target age
```

The first time a dataset is trained on, clocksmith holds out cells for
evaluation (5,000 by default, stratified by the target) and records which in
`split.json`. Every later run on that dataset is scored on the same cells,
and no run ever trains on them.

The training log records the cell counts for each split, the epoch selected on validation data and the location of the saved run. Use `-q` to hide progress or `-v` for more detail.

## 2. Look at the data first

```bash
clocksmith eda drosophila_head_aging.h5ad
```

writes `results/drosophila_head_aging/eda/report.html`: cells per class,
sequencing depth per class, PCA and UMAP, the correlation of the most variable
genes, and any `.obs` column that gives a class away on its own. Read
[](checks.md) if it warns you.

## 3. Try variants

A queue of experiments is a loop. `skip_existing=True` returns runs that
already finished with the same settings, so an interrupted loop can simply be
run again.

```python
for sex in ["male", "female"]:
    for model in ["cnn", "mlp", "logistic"]:
        clocksmith.train("drosophila_head_aging.h5ad", sex=sex, model=model, skip_existing=True)
```

## 4. Look at the results

```python
clocksmith.runs("drosophila_head_aging.h5ad")
```

```bash
clocksmith runs drosophila_head_aging.h5ad
```

lists every run with its scores, and marks the best run of each kind (same
target, same cells). `best` and `latest` work anywhere a run is expected:

```bash
clocksmith evaluate best
clocksmith explain best           # SHAP: which genes drive it
```

See [](results.md) for what each run folder holds.

## 5. Use a clock

```python
run_dir = clocksmith.find_run("drosophila_head_aging.h5ad", "best", sex="female")
clocksmith.evaluate(run_dir, sex="male")                     # on other held-out cells
clocksmith.evaluate(run_dir, data="another_lab.h5ad")        # on another dataset
table = clocksmith.predict(run_dir, new_cells, missing_genes="zero")
```

[](acceleration.md) shows how to compare predicted age between the
groups of an experiment.
