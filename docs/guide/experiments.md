# Running many experiments

## Repeat a fit in Python

In Python, a batch of experiments is a loop over `train`:

```python
for seed in [42, 11, 1, 100, 999]:
    for sex in ["male", "female"]:
        clocksmith.train(
            "drosophila_head_aging.h5ad",
            preset="timeflies",
            sex=sex,
            seed=seed,
            skip_existing=True,
        )

clocksmith.runs("drosophila_head_aging.h5ad")
```

`skip_existing=True` returns a run that already finished with exactly these
settings instead of training it again. If the loop is interrupted, a
crash or a closed laptop, run the cell again and it continues where it
stopped. Change any setting and that run is trained afresh.

Train on one group and test on another the same way:

```python
for train_sex, test_sex in [("female", "male"), ("male", "female")]:
    run = clocksmith.train("drosophila_head_aging.h5ad", sex=train_sex, skip_existing=True)
    clocksmith.evaluate(run.run_dir, sex=test_sex)
```

Each evaluation is written inside the run, under `evaluations/males/`
(or whichever cells it scored), next to the run's own scores.

## Reproduce a single fit

```python
import clocksmith

run = clocksmith.train(
    "cells.h5ad", target="age", model="mlp",
    settings={"holdout.n_cells": 0.1}, skip_existing=True,
)
print(run.run_dir)
print(clocksmith.runs("cells.h5ad"))
```

This example tests random cells. For a claim about new samples, reserve **whole samples for both validation and testing**. For example, with libraries A–F, use A and B to fit, C and D to stop training, and E and F to test. Make sure training includes every target class. Give each split its own dataset name.

```python
strict = clocksmith.train(
    "cells.h5ad", dataset="by-library", target="age",
    settings={
        "holdout.group_by": "library",
        "holdout.test_groups": ["E", "F"],
        "holdout.validation_groups": ["C", "D"],
    },
)
```

Each dataset gets a folder in `results/` with `split.json`, `summary.csv` and a directory per run containing the model, preprocessing, configuration, scores and per-cell predictions. Choose models using validation scores. Reserve the test set for reporting.

## Preview and run a queue

For a batch to leave running on a server, list the variants in a file:

```yaml
# models.yaml
data: drosophila_head_aging.h5ad
preset: timeflies             # optional; or base: my_config.yaml
runs:
  cnn: {}
  mlp: {model.name: mlp}
  forest: {model.name: random_forest}
  males: {data.sex: male}
```

```bash
clocksmith queue models.yaml --dry-run
clocksmith queue models.yaml
```

The preview validates settings and lists pending and reusable runs. It does
not train or write a split. Use `clocksmith check` separately to inspect
the data. In Python call `clocksmith.queue(Path("models.yaml"), dry_run=True)`
after importing `Path` from `pathlib`. The CLI alias `compare` still works.

The comparison CSV is replaced atomically after each successful run.
Reusing a finished run requires matching settings, input and split identity.

Paths in the file are read from the file's own folder. Each variant is
trained in its own process and gets its own run folder. Variants that already
finished are reused, so running the command again after an interruption
trains only what is missing; `--fresh` trains everything again. The table of
validation and held-out scores is printed and saved as `models.csv` in the
dataset's results folder.

Repeating one configuration over seeds is a comparison too:

```yaml
# seeds.yaml
data: drosophila_head_aging.h5ad
preset: timeflies
runs:
  seed42: {seed: 42}
  seed11: {seed: 11}
  seed1: {seed: 1}
  seed100: {seed: 100}
  seed999: {seed: 999}
```

## Hyperparameter search

```yaml
# search.yaml
data: drosophila_head_aging.h5ad
method: tpe          # tpe | random | grid
n_trials: 30
space:
  training.learning_rate: {low: 1.0e-4, high: 1.0e-2, log: true}
  cnn.dropout: {low: 0.1, high: 0.6}
  training.batch_size: [16, 32, 64]
```

```bash
clocksmith tune search.yaml
```

A range (`low`, `high`, optionally `log`) is sampled. A list gives the
available choices. Install the `tune` extra to run the search. Trials go
to `search.optuna.db` and `search-trials.csv`. To fit the winner, run
`clocksmith train -c search-best.yaml`.

Increase `n_trials` to extend a random or TPE search. Keep the data, split,
base settings, sampler and ordered search space unchanged. Each trial uses
a seed derived from its trial number. If you change the experiment or have
an older database without an input record, use a new filename to preserve
the earlier search. Use `--fresh` only to replace its trial history.

Selection uses validation scores. Keep the held-out results out of decisions
about which configurations to try next.
