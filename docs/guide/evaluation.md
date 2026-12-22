# Evaluation

`clocksmith train` scores the model on the held-out nuclei when it finishes;
`clocksmith evaluate [RUN]` does it again later. `RUN` is a run's folder or
name, `latest` (the default) or `best`.

## Scoring other cells

A clock can be scored on cells it was not trained for, without retraining:

```python
run = clocksmith.find_run("drosophila_head_aging.h5ad", "best", sex="female")
clocksmith.evaluate(run, sex="male")                    # held-out males of the same dataset
clocksmith.evaluate(run, cell_type="glia")              # held-out glia
clocksmith.evaluate(run, data="another_lab.h5ad")       # every cell of another dataset
```

```bash
clocksmith evaluate best --sex male
clocksmith evaluate best --data another_lab.h5ad
```

Cells of the same dataset are always drawn from its held-out cells, so a
model is never scored on cells it trained on. Another dataset is scored in
full, since the model never saw any of it; it must have the target column.
Each evaluation writes the files below to `evaluations/<cells>/` inside the
run (`evaluations/males/`, `evaluations/another_lab/`), using the run's own
preprocessing.

## `metrics.json`

Classification
: accuracy, macro F1, one-vs-rest AUC, per-class precision and recall, and
  the confusion matrix. When the classes are numbers, also
  `expected_value_mae`: the mean absolute error, in the classes' own units,
  of the probability-weighted age.

Regression
: MAE, RMSE, R² and Pearson's r.

Baselines
: under `baselines`, the same scores for predictors that know no biology.
  `majority_class` always guesses the commonest training class and
  `class_prior` guesses at random in proportion to the training classes
  (for regression, `mean` and `median`). `sequencing_depth` is a model given
  only each nucleus's total counts and number of detected genes. A clock is
  only as interesting as its margin over these.

## `predictions.csv`

One row per held-out nucleus: its `.obs` metadata, the predicted class, the
probability of every class, and for numeric classes the expected value.

## Scores by group

```bash
clocksmith train -s "evaluation.group_by=[sex, afca_annotation_broad]"
```

writes `metrics_by_group.csv` with one row for each sex and each cell type.
Accuracy is the number to read there; macro F1 is taken over the classes a
group contains, so it means little for a group with a single class.

## Gene attributions

```bash
clocksmith explain [RUN]
```

This computes SHAP values for a sample of held-out nuclei, with training nuclei
as the background, and writes `gene_importance.csv` (mean absolute SHAP per
gene, one column per class, most important genes first) and
`shap_values.npz`. Set `evaluation.shap: true` to do this as part of every evaluation.
Keep the original counts and split available. To explain a run trained in memory,
call `clocksmith.interpret.explain(run_dir, adata)` with the original cells.

Logistic, ridge, lasso and elastic-net models use linear SHAP. For an ordinal
clock, `above_30` explains the fitted log odds of exceeding the 30-day group
before the monotonic adjustment. It does not explain the final probability
of a 30-day prediction. For a binary linear classifier the single margin
refers to the second class.

Attributions say what the model used, not what causes aging. If a
confounder is present (see [](checks.md)), the genes that mark the
confounder will rank highly.

## Check gene stability

For repeated fits from one dataset directory, select a common training
background and a common held-out panel. This separates the effect of varying
the fit from that of drawing different cells for SHAP. The example needs
at least 16 eligible cells per observed age and sex in **both** pools.

```python
import clocksmith as cs

runs = {"42": "results/head/fit-42", "11": "results/head/fit-11"}
panel = cs.explain_replicates(
    runs, strata=["age", "sex"], include={"sex": ["male", "female"]},
    per_group=16, seed=1234, explainer_seed=19,
)
genes = cs.ranking_stability(panel.importance, top=100)
print(genes[genes.top_count == len(runs)].head())
print(cs.compare_rankings(panel.importance, top=100))
```

`panel.background` contains only cells used in training by **every** fit.
`panel.cells` contains the held-out IDs. Use `adata=` for in-memory data.
Keep these IDs private. This workflow requires the original data and split
and leaves the individual run folders untouched. For a different cohort,
adapt or omit the sex filter and choose grouping columns appropriate to it.
Change `seed` to assess sensitivity to sampled cells. Change `explainer_seed`
to test variation in the gradient approximation.

If you already have SHAP tables, pass a mapping of names to CSV files or
run folders directly to `cs.ranking_stability`. Every rank is calculated
within the genes measured in all fits. Ties use gene ID order. Include
`reference=gene_ids` to mark membership in a published list. All reference
IDs must be measured. Use a stated mapping for renamed or missing genes.
The table reports the fraction of fits containing each gene in the top N,
its rank for each fit and its best, worst and mean ranks. Rank stability
measures agreement between fits. Testing a mechanism requires separate evidence.
