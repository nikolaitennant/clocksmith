# The results folder

## Grouped studies

Open `index.html` in the study's output folder. For `clocksmith demo`, that is
`results/demo/index.html`. Start by comparing the clock with the simple controls
on the same held-out samples. Then check which samples had the largest errors.

| Question | File |
|---|---|
| Which samples were used for training, validation and testing in each fold? | `splits.csv` |
| How did the clock do on each sample? | `samples.csv` for summaries and `predictions.csv` for individual predictions |
| How well did simpler predictors do? | `controls.csv` |
| How were models selected? | `validation.csv` and `leaderboard.csv` for selection, `outer.csv` for the test results by fold |
| What would I need to repeat the study? | `study.yaml`, `reproduce.txt` and the original inputs |
| What should I report? | `methods.md` and `model-card.md` |

The held-out scores describe the selection procedure. The validation
ranking can include models that were never selected for a test fold.
For a separate test score per recipe, [compare fixed models](studies.md#compare-fixed-models).
To test the saved clock
on new data, keep the study folder intact and follow the [transfer guide](transfer.md).

## Single runs

For commands such as `clocksmith train`, the dataset has its own folder,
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
and when, as in `age-males-logistic-20261218-193005`. Check that runs used
the same input and split before comparing scores.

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

### Read the split before the score

Suppose a row reports `test_unit=cell`, `group_column=library`,
`test_groups=8` and `shared_groups=8`. All eight test libraries also supplied
training or validation cells. The score tells you how well the model
predicts other cells in those libraries. To test performance on a new
library, [hold out whole libraries](data.md#which-cells-are-held-out).

| Column | How to read it |
|---|---|
| `test_unit`, `validation_unit` | What was kept together for testing and for validation. A grouped test can still use a cell split for validation. |
| `weighting`, `test_cells` | Each scored cell contributes once. Larger libraries have more influence. |
| `group_column` | The configured holdout group takes priority. Otherwise Clocksmith looks for donor, animal, sample and library labels, including names ending in `_id`. |
| `test_groups`, `shared_groups` | Distinct test labels and how many also occur in the filtered training or validation pool. A blank means unknown. Zero means the labels were checked and none overlapped. |
| `split_status` | Whether the saved split still matches the one recorded at fitting. Older runs can show `unknown`. |

Read `metrics.json` under `split.groups` to see every recognised grouping.
Separate libraries can still come from the same donor. Check that IDs refer
to the intended biological units. For `evaluate(..., data=...)`, the reported
test unit is `external` and independence remains unverified.

`best` uses validation accuracy or the lowest validation MAE for the same
target and cell selection. Runs marked `changed` are excluded. Older records
without split fingerprints compete only in comparisons made entirely of
older records. Verify those comparisons against your original records.

## The split

`split.json` lists the held-out cells by name, with the settings and the
dataset size they were chosen for. If the data file changes size or loses
held-out cells, clocksmith refuses to use the split rather than score models
on different cells. `clocksmith setup --force` chooses again, which makes
earlier runs' scores incomparable with later ones. Rescoring checks the saved
input signature before writing predictions. If the inputs or split changed,
restore the original files or train a separate run under a new `data.name`.
