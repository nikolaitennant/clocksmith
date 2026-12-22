# The results folder

Everything clocksmith writes about a dataset goes in one folder,
`<output.root>/<dataset>/`, named after the data file (or `data.name`).
`output.root` is `results` unless you change it.

```
results/drosophila_head_aging/
  split.json                             the held-out cells, chosen once
  summary.csv                            every run, one row each
  eda/                                   clocksmith eda
  batch_corrected.h5ad                   clocksmith batch-correct
  age-all-cells-cnn-20261218-191230/     one folder per run
  age-males-logistic-20261218-193005/
```

## Run folders

A run's folder name says what it predicted, on which cells, with which model
and when: `age-males-logistic-20261218-193005`. Runs with the same target and
the same cells (the first two parts) can be compared directly; `best` picks
among them.

| File | Contents |
|---|---|
| `config.yaml` | every setting the run used |
| `run.json` | what it predicted, when, with which package versions, and its validation scores |
| `preprocessor.json` | the genes, class order and scaling fitted on the training cells |
| `model.pt` (or `model.ubj`, `model.joblib`) | the trained model |
| `history.json` | loss per epoch (neural networks) or per boosting round (XGBoost) |
| `metrics.json` | scores on the held-out cells, with the baselines |
| `metrics_by_group.csv` | scores per value of `evaluation.group_by` |
| `predictions.csv` | one row per held-out cell: its metadata, prediction, class probabilities and expected age |
| `plots/` | training curves, confusion matrix, ROC curves, predicted age by true age, scores by group |
| `shap_values.npz`, `gene_importance.csv` | from `clocksmith explain`; reused until the model or settings change |
| `evaluations/<cells>/` | the same files, for each time the run was scored on other cells or another dataset |

Evaluation reads everything back from the folder, so a model is always scored
with the preprocessing and settings it was trained with.

## The summary

`summary.csv` is rewritten after every run. It has one row per run: its name,
when it was made, target, task, cells and model, its validation and held-out
scores, and `best`. `clocksmith runs` prints it; `clocksmith.runs()` returns
it as a table to sort and filter.

`best` is the run with the highest validation accuracy (lowest validation
error for regression) among runs on the same target and cells. It is chosen
on validation cells, never on the held-out cells, so its held-out score stays
an honest estimate.

## The split

`split.json` lists the held-out cells by name, with the settings and the
dataset size they were chosen for. If the data file changes size or loses
held-out cells, clocksmith refuses to use the split rather than score models
on different cells. `clocksmith setup --force` chooses again, which makes
earlier runs' scores incomparable with later ones.
