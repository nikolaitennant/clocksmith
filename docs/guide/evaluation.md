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
clocksmith evaluate best -c training.yaml --data another_lab.h5ad --layer counts
```

The training configuration selects the run. Use `--data` only for the
cohort you want to score. Without it the command uses the saved holdout.
With it the command scores all eligible rows in the supplied cohort,
which must have the target column. The saved expression layer is the default.
In Python, pass `layer="counts"` to select a differently named query layer.

Clocksmith checks for the original file. New runs also record a signature
to detect a complete copy of the expression matrix. Subsets, transformed
copies or new measurements of the same subjects may pass these checks.
Verify that donor IDs are independent before describing a result as external
validation. Use the [grouped workflow](studies.md) to test new donors.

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

Linear and tree models use every selected training cell in the saved background.
Tree explanations use interventional SHAP on the model's raw output. For a
random forest classifier this is a class probability. For an XGBoost classifier
it is a margin. Larger backgrounds cost more time. Neural networks use expected
gradients and sample paths from the selected cells, so their estimates can vary.

Through 0.2.0, linear explanations could use only 100 of the recorded background
cells. Tree explanations used training counts along tree paths. Rerun
`explain` to recompute old explanations before comparing rankings. Save a
copy of earlier results first if you need both. Keep any manual edits in a
separate file. If the saved CSV changes, the next call recomputes the ranking.

A high ranking shows how a model used a feature relative to the reference.
Correlated genes can substitute for one another. Combining values from
different cells can also create implausible profiles. Check for batch and
sample effects (see [](checks.md)) before interpreting a ranking biologically.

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
within the genes measured in all fits. Tied genes share their average rank. Include
`reference=gene_ids` to mark membership in a published list. All reference
IDs must be measured. Use a stated mapping for renamed or missing genes.
The table reports the fraction of fits containing each gene in the top N,
its rank for each fit and its best, worst and mean ranks. Rank stability
measures agreement between fits. Testing a mechanism requires separate evidence.

If a model gives only 12 genes nonzero importance, a top 100 list could
include 88 arbitrary genes. When a tie crosses the cutoff, `compare_rankings`
sets `supported=False` and withholds the overlap and Fisher p-value. You can
still inspect Spearman correlation if both rankings vary. For a fixed list,
`ranking_stability` asks you to choose a cutoff that keeps ties together.
Choose it using the source fits before looking at the validation cohort.

## Select a gene panel

To test a biological hypothesis, choose the panel before looking at held-out predictions. In this example, `study` is a [prepared study](studies.md). Substitute the annotation column and release from your own data.

```python
panels = {
    "all": {"model.name": "ridge"},
    "coding": {
        "model.name": "ridge",
        "genes.annotation": "gene_biotype",
        "genes.types": ["protein_coding"],
        "genes.version": "annotation release 1",
    },
}
plan = cs.plan(study, models=panels, task="regression", ensemble=False, folds=3)
print(plan.preview())
```

Alternatively use `"genes.include": ["gene-1", "gene-2"]` with `genes.version` in place of the annotation and types. Files use exact IDs in matrix order. The grouped plan checks the filters before fitting. Each versioned run writes `gene-panel.json` with absent IDs, missing annotations and the ordered features remaining after any training-only selection. To hold a gene permutation fixed across training seeds, set both `genes.shuffle` and `genes.shuffle_seed`.

## Compare clock genes with expression changes

Start with one ranking and one expression contrast, matched on sex, age and cell type where appropriate. In the example the contrast contains a `gene` column, signed `logfoldchanges` (case minus reference) and adjusted p-values in `q`.

```python
import pandas as pd
import clocksmith as cs

contrast = pd.read_csv("contrast.csv", keep_default_na=False, na_values=[""])
ranking = cs.gene_importance("results/reference-fit")
measured = set(contrast["gene"]) & set(ranking.index)
hits = cs.directional_overlap(ranking, contrast, top=50, cutoff=0.05, universe=measured)
print(hits["direction"].value_counts())
hits.to_csv("directions.csv", index=False)
```

Ranks are fixed before matching. An unmeasured gene keeps its place in the top 50. The direction refers to expression in the contrast. SHAP importance alone gives no direction of effect. For a sample-level contrast from `cs.differential_expression`, pass `effect="delta_log2_cpm"`. With insufficient replication, restrict interpretation to descriptive differences and use `cutoff=None`.

For a pathway analysis, read a local GMT file with `pathways = cs.read_gmt("pathways.gmt")`. Use `cs.enrich(selected, pathways, universe=measured)` with a nonempty set of selected genes and the appropriate eligible background. Record the gene identifier mapping, annotation release and selection rule. The enrichment calculation uses Fisher tests with Benjamini–Hochberg adjustment.
