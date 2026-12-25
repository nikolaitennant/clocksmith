# Build and test an aging clock

To test a clock on new animals, keep each animal's cells together in every
split. Start with the [Python quick start](../quickstart.md) or run the
[same study from YAML](configuration.md#a-grouped-study).

Run `examples/build-a-clock.ipynb` from the checkout for a complete synthetic experiment, including an intervention that changes cell composition. The notebook downloads nothing. The [collection](collection.md) describes six research recipes and the source datasets.

To compare donor-level pooling, save a versioned clock or validate a second cohort, follow [Freeze a clock](transfer.md) with `examples/transfer.ipynb`.

## Start with the experimental unit

Use one persistent ID for every animal or donor. Give related technical replicates the same ID. If the strongest available ID denotes a library, describe the result as generalization to other libraries. Repeated measurements of the same animal at different ages need a longitudinal design. This workflow requires one age per ID.

When the table contains both `animal_id` and `library`, set `sample="animal_id"` explicitly. Treating several libraries from the same animal as independent would overstate the sample count even if the libraries stay together in the outer test split. Clocksmith checks common subject ID columns before assigning folds. Verify custom identifiers yourself.

A batch warning can also appear when every age shares a batch with another age. For example, ages 1 and 2 in one batch and ages 3 and 4 in another leave no shared age connecting the two batches. An apparent difference between ages 1 and 4 could come from the batch.

```python
import clocksmith as cs

print(cs.inspect_data("brain.h5ad"))
study = cs.prepare(
    "brain.h5ad", age="age", sample="mouse", batch="batch",
    cell_type="cell_type", sex="sex", units="months", layer="X",
    preprocessing="auto", highly_variable=2000,
)
study.report("results/review")
print(study.retention())
```

Read `review.html` before launching a queue. Omit optional fields that you lack. The reader suggests common aliases and asks for a choice when age or sample names are ambiguous. Check those choices, especially if the only available sample field is a library. The report counts repeated expression profiles, zero rows, missing replication and possible batch or depth effects. If one study contains all the youngest animals, additional model capacity cannot separate its effects from age.

### Counts and labels

| Input | How to read it |
|---|---|
| AnnData or `.h5ad` | Choose `layer="X"`, a named layer or `layer="raw"` for `.raw.X`. Verify that the source contains counts. |
| 10x H5 | Use a `.h5` file. Set `gene_ids=True` for stable IDs. |
| Matrix Market | Put `matrix.mtx`, `barcodes.tsv` and `features.tsv` or `genes.tsv` together. Compressed files are supported. The stored matrix is genes by cells. |
| Labelled CSV or TSV | The first column holds observation IDs. Set `genes_in_rows=True` to transpose a gene by cell table. |
| Separate annotations | Supply `metadata="samples.tsv"` or an indexed DataFrame with one row per exact observation ID. Prefix recurring barcodes with their sample identity at the source. |

Duplicate IDs, blank IDs and mismatched annotation sets require a decision. For recurring barcodes, include the library in the cell identifier even when multiple libraries come from one donor. Keep the original donor ID for grouping. Resolve gene aliases against the appropriate genome annotation before fitting. The loader never silently deduplicates or combines features.

### Choose a processing recipe

| Recipe | Consequence |
|---|---|
| `inspect` | Check the input without filtering or fitting. |
| `auto` or `log` | Require nonnegative integer counts. Scale each profile to 10,000 across the selected model genes, then take log1p. A zero row stays zero. Integer values alone cannot prove the data are counts. |
| `raw` | Pass counts through unchanged. Use the standalone `timeflies` preset for its original training recipe and split. |
| `manual` | Accept already prepared nonnegative values. Supply the same scale and feature selection in the query. |
| `scvi` | Specify a technical batch. Each fold and seed fits a correction on training data only. Every batch must occur there. The study takes log1p of corrected counts and standardizes genes using training statistics. Use this for a sensitivity study. New fits save a [portable transform](transfer.md) for complete raw query counts. |

Variable genes are selected in training data separately for each fold. Auto never chooses scVI or removes outliers. To filter, add an explicit rule such as `qc={"min_counts": 200, "min_genes": 80}` after reviewing your own distributions. The audit includes per-sample median absolute deviation flags. Supply a verified `mito_prefix` for mitochondrial fractions or `doublets=True` for per-sample Scrublet scores. Optional limits include `max_mito_percent`, `max_doublet_score`, `max_counts` and `max_genes`. Numbers in this guide illustrate syntax. Set thresholds using your organism, assay and design.

## Compare candidates fairly

Choose a question first. To get one test score per model, use
[fixed models](#compare-fixed-models). To check how well a procedure
chooses a model for new samples, put the candidates in a single study.
This example classifies age groups with multiple independent animals in each group.

```python
models = {
    "ridge": {},
    "ordinal": {},
    "dense": {"model.name": "mlp", "mlp.hidden_layers": [64, 32]},
    "compact": {"model.name": "cnn", **cs.cnn_settings("small")},
    "wide": {
        "model.name": "cnn",
        **cs.cnn_settings(filters=[32, 96], dense=[64], dropout=0.25),
    },
}
queue = cs.plan(
    study, models=models, folds=4, seeds=[42, 11], ensemble=True,
    objective="unit_accuracy", settings={"training.epochs": 15},
    details={"species": "mouse", "tissue": "brain", "gene_namespace": "symbols"},
    output="results/brain",
)
print(queue.preview())
comparison = cs.run_plan(queue)
print(comparison.leaderboard())
print(comparison.scores())
```

This example requests 40 model fits. `preview()` estimates one dense float32 expression matrix, numeric prediction arrays and dense correction layers. Disk usage also includes model weights, tables and reports. Peak memory depends on the architecture and batch size.

A fold holds out a set of samples for testing. The next fold supplies separate validation samples for early stopping and model selection. All other samples supply training data. Default rotations distribute age groups across folds. For an existing design pass `folds=[["a", "b"], ["c", "d"], ["e", "f"]]` with every eligible sample exactly once. Classification requires three or more samples per class and class coverage in training. Use `cs.train` for a prespecified split outside this design.

Seeds are repeated fits of the same cohort. An integer `seeds=5` expands to 42, 11, 1, 100 and 999. Use `seeds=[5]` for one fit with seed 5. Within a candidate, average class probabilities or regression estimates before scoring. `ensemble=True` adds an equal average of the candidates. Provide a mapping of positive, prespecified weights to change the mixture. The ensemble competes like any other candidate. Ties favor the first recipe. Disagreement records spread among components and has no confidence-interval interpretation.

| Goal | Choose | Report |
|---|---|---|
| Classify unseen samples | `task="classification"`, `objective="unit_accuracy"` | Mean within-sample fraction correct. Also inspect macro F1, Brier score, reliability bins and confusion matrix. |
| Estimate chronological age | `task="regression"`, `objective="unit_mae"` | Average predictions within each subject, then average absolute errors across subjects. |
| Score numeric age classes | `objective="unit_mae"` with classification | Probability-weighted age. The classifier cannot validate intermediate ages that were never measured. |

Other objectives include `accuracy`, `macro_f1`, `brier` and `mae`. The validation leaderboard weights folds equally. The outer predictions estimate performance of the entire selection process. Confidence intervals resample independent IDs with fixed predictions. They exclude the uncertainty from fitting new clocks. Never retune on the outer results and describe them as a fresh confirmation.

### Change the model

See [models](models.md) for the built-in choices. `models="all"` includes applicable built-ins, omitting ordinal for nonnumeric targets or regression and XGBoost where unavailable or on macOS. Prefer a small, prespecified list. The default ridge and logistic classifiers can fit the same L2 model. Avoid giving identical choices duplicate votes.

```python
from sklearn.linear_model import LogisticRegression

def make_classifier(*, seed, strength=0.25):
    return LogisticRegression(C=strength, max_iter=5000, random_state=seed)

cs.register_model("classifier-v1", make_classifier)
custom = cs.plan(
    study,
    models={"classifier-v1": {"model.options": {"strength": 0.1}}, "mlp": {}},
    output="results/custom",
)
```

A scikit-learn factory creates a fresh estimator for each fit and accepts the same dense or sparse feature matrix as the built-ins. Classification requires `predict_proba` and encoded `classes_` in order. Regression must return one finite number per row. For PyTorch use `kind="torch"` and accept `seed`, `n_genes` and `n_outputs`. Return a fresh `nn.Module` mapping a batch of expression vectors to logits or one regression output. Register the same versioned factory before restoring a custom network. Change the name when its implementation changes. Configuration files never import arbitrary Python paths. Load joblib files only from trusted sources.

## Compare fixed models

Does a wider neural network predict age more accurately? Would the answer
change if you used raw counts? Pick the comparisons before looking at scores.
`compare_recipes` fits each model with each requested transform and holds out
the same animals for every fit in a fold.

```python
import clocksmith as cs

cell_study = cs.prepare(
    cs.datasets.synthetic(), age="age", sample="animal", units="months", layer="X",
)
animals = cell_study.bulk()
models = {
    "ridge": {},
    "narrow": {"model.name": "cnn", **cs.cnn_settings(filters=[16], dense=[32])},
    "wide": {"model.name": "cnn", **cs.cnn_settings(filters=[64], dense=[32])},
}
comparison = cs.compare_recipes(
    animals, models, preprocessing=["log", "raw"], task="regression",
    folds=3, seeds=[42, 11], settings={"training.epochs": 10},
    device="cpu", output="results/comparison",
)
print(comparison.grid)
```

Open `results/comparison/index.html`. Each entry in the grid is the mean
absolute error in months per animal. Lower is better.

- **Read down a column** to compare the two networks with the same inputs.
  Only the number of filters changes. Ridge is a simpler reference model.
- **Read across a row** to compare raw counts with counts scaled to 10,000
  per profile and transformed with log1p. Here a profile is one animal's
  summed counts.
- **Check the depth control.** In this simulation older animals tend to have
  more total counts. A clock can use that clue without learning much about
  which genes change with age.

This short example makes 36 fits. It illustrates the workflow on simulated
counts. For a quicker comparison, use `models=["ridge", "elastic_net"]` and
omit `preprocessing` to keep the transform from `prepare`. You can also hold
one model fixed with `models="ridge"` and vary only preprocessing. Supply a
study prepared from counts to change transforms. Keep manually processed
values on their original scale.

For a batch correction comparison, pass `batch=` to `prepare` and use
`preprocessing=["log", "scvi"]` with the [optional scVI dependencies](../installation.md).
Every batch must occur in each training fold. Only scVI uses `correction=`
settings. Budget for a correction fit per model, fold and seed.

```python
print(comparison.scores[["unit_mae", "delta", "lower", "upper", "wins", "ties", "losses"]])
ridge = comparison.benchmarks["log/ridge"]
folds = [list(f.test) for f in ridge.plan.folds]
```

The first model with the first transform is the reference, here `log/ridge`.
A negative `delta` means less error than the reference. For classification
the score is the average fraction correct per animal, so positive is better.
Predictions are averaged across seeds before scoring. The intervals resample
paired animals, holding the fitted clocks fixed. To change the reference
for a specific comparison, pass the relevant entries from
`comparison.benchmarks` to `cs.compare_clocks`.

A gain on these animals is a reason to test the idea on fresh animals.
For model selection within each fold, use [a single benchmark](#compare-candidates-fairly).
To ask whether the same genes matter in another study, see
[gene replication](replication.md).

### Can two clocks improve on either one alone?

Choose two clocks and their weights before looking at the test scores.
For example, compare a ridge clock on log counts with a network on raw
counts using the fitted models above. No additional training is needed.

```python
ridge = comparison.benchmarks["log/ridge"]
network = comparison.benchmarks["raw/narrow"]
blend = cs.ensemble([ridge, network])
paired = cs.compare_clocks(
    {"ridge": ridge, "network": network, "blend": blend}, reference="ridge",
)
print(paired[["unit_mae", "wins", "ties", "losses"]])
```

Check the blend against **both** individual clocks. It can help when their
errors offset one another. When both overestimate the same animals, averaging
can preserve that bias. Reusing the test results to pick weights makes that
score exploratory. Learn weights on separate training or validation predictions
and reserve a new test cohort for the final comparison.

`ensemble` averages numeric ages or class probabilities. For unequal weights,
pass `weights=[2, 1]` to give the first clock twice the weight. A benchmark
contributes the held-out predictions of each fold's validation winner. The
returned result contains predictions for this cohort. Keep the component
clocks and the weights to apply the same rule to future samples.

The clocks may use different genes or assays. The predictions must describe
the same observations, samples, age units, target and test folds. Verify the
meaning of age groups and the origin of each model. For separate assays,
first obtain one aligned reading per shared animal. Never pair unrelated
cells by row number. A senescence score and a chronological age estimate
answer different questions and cannot be averaged into an age.

### Do the same genes keep coming up?

Two clocks can have similar accuracy and rely on different genes. With
`pip install "clocksmith[shap]"`, follow the comparison above with:

```python
evidence = comparison.explain(per_sample=1, seed=42)
print(evidence.sensitivity(top=10)[["left", "right", "factor", "shared"]])
genes = evidence.stability(top=10)
print(genes[["top_count", "best_rank", "worst_rank"]].head(10))
genes.to_csv("results/comparison/genes.csv")
evidence.panels.to_csv("results/comparison/panels.csv", index=False)
```

Each animal in this example has one pooled profile. For individual cells,
increase `per_sample` and repeat with a different seed to check sampling
variability. Every eligible sample must have enough observations. Each
held-out sample counts equally, even when folds differ in size. Clocksmith
checks the original predictions and reuses the fitted models. The SHAP
background comes only from training samples in the corresponding fold.

- Read `shared` as the number of genes in both top lists when one setting
  changes. A tie across the cutoff or zero importance can prevent a comparison.
- Read `top_count` as the number of recipes that select the gene. The scores
  average absolute contributions across outputs and training seeds before
  ranking. Use `evidence.by_seed["raw/wide"]` to inspect individual fits.
- Check `evidence.coverage` first if you selected variable genes. Only genes
  fitted in every run have comparable ranks. This workflow requires the
  original inputs and excludes scVI-corrected comparisons.

For a cell-level comparison, pass a boolean Series indexed by the study's
observation IDs. For example, `subset=study.cells.obs["sex"].eq("female")`
restricts both the test and reference panels. Supply `background=` with
a separate mask and keep `seed` and `subset` fixed to change just the training
reference. Check the saved IDs in `panels` before interpreting a difference.
Each fold needs eligible test and training samples.

These scores describe the individual models. For a neural classifier, SHAP
explains class scores before softmax. A gene may rank highly because of cell
type, sample preparation or a correlated feature. To investigate an age trend,
measure the direction and size of the change in independent samples.

### Compare individual cells with pseudobulk

`compare_clocks` requires matching observation IDs and the same pooling.
A cell model predicts 432 rows here, while the pseudobulk model predicts
18. To compare the two, reuse the ridge folds above and pair the errors
per animal in `samples.csv`. For the cell model, Clocksmith averages each
animal's predictions before taking the absolute error.

```python
import pandas as pd

per_cell = cell_study.benchmark(
    models=["ridge"], task="regression", folds=folds,
    device="cpu", output="results/fixed-ridge-cells",
)
assert per_cell.plan.folds == ridge.plan.folds

def samples(fit):
    rows = pd.read_csv(
        fit.plan.output / "samples.csv", index_col=0,
        dtype={"animal": str}, keep_default_na=False,
    )
    assert rows.index.is_unique
    return rows.sort_index()

cell, bulk = samples(per_cell), samples(ridge)
assert cell.index.equals(bulk.index)
assert cell["observed"].equals(bulk["observed"])
print((cell["mae"] - bulk["mae"]).mean())
```

A negative value means the cell model had a smaller average error in months.
For a comparison of summed counts, mean pooling and learned attention,
see [pooling on the same animals](replication.md#compare-pooling-on-the-same-animals).

### Other experiments

1. For a study with cell type labels, `study.bulk(by_cell_type=True, min_cells=20)` aggregates by sample and cell type while keeping every animal together. Raw counts are required. Retained sample metadata must be constant within each aggregate.
2. Train separate clocks with `cs.train_by(study, group="cell_type", models=["ridge", "mlp"], output="results/types")`. Read `groups.csv` for groups with insufficient replication. Compare errors on shared samples before drawing conclusions.
3. Compare the clock with the median or majority, depth, technical batch and cell-type composition controls. Each available control gets one feature row per subject. `permutations=1000` also shuffles numeric ages across held-out sample means with predictions fixed. This is a diagnostic. It does not refit the full selection pipeline under a null hypothesis.

### Check what explains the score

A low error can have a simple explanation. When batches correspond to different ages, even a model without expression data can look accurate. The report compares each control with the clock on the same held-out samples. It uses sample-level absolute error for regression and mean within-sample accuracy for classification. A warning calls for a look at the study design. This comparison is descriptive and never selects a model.

* `batch_only`, `sex_only` and `batch+sex_only` use one training mean or majority label per group. Majority ties use the first label in text order. The separate `batch` model uses batch proportions. A sample spanning several batches has no single batch label for the lookup.
* In `controls.csv`, `matched` and `n_train` show where a lookup obtained its prediction. The joint rule falls back to batch, then all training samples. Inspect fallback counts before comparing results across cohorts. For your own split call `cs.metadata_controls(train, test, target="age", batch="batch", sex="sex")` with one row per donor indexed by ID.
* `feature-support.csv` compares the mean input per held-out sample with the training samples in that fold, before model-specific preprocessing. It counts values outside the observed range, reports the largest absolute standardized distance, and lists training constants that change as a separate count with one example. With few donors, many genes can fall outside the range by chance. Inspect the measurement, its scale and the prediction together. A large value does not identify the cause of an error.
* For another cohort, call `cs.feature_support(source, external)` on aligned sample-by-feature tables using common units. Check coverage separately before restricting to shared genes. This diagnostic cannot detect every joint distribution shift.

### Record tuning folds

Some estimators choose a penalty inside the training set. Their defaults may split rows by position. Clocksmith cannot infer or override the private tuning logic of an arbitrary estimator. If your estimator accepts explicit validation pairs, use the current training IDs and keep any scaling inside each fit. The example assumes a numeric age, one row per donor, and independent validation probes. Reserve your final test for the locked model.

```python
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# X and probe are feature tables indexed by donor. y is indexed like X.
folds = cs.inner_folds(X.index, n_splits=4, seed=42)
folds.save("inner.csv")
folds = cs.InnerFolds.load("inner.csv")

def predict(order, splits):
    search = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": [0.1, 1.0, 10.0]},
        cv=splits,
        scoring="neg_mean_absolute_error",
    )
    search.fit(X.iloc[order], y.loc[X.index[order]])
    return pd.Series(search.predict(probe), index=probe.index)

changes = folds.order_stability(X.index, predict)
print(changes["max_abs_change"].max())
```

For a study plan, `plan.folds[0].inner_folds(n_splits=4)` uses only the first fold's training IDs. Supply the ID of every row in its actual order to `folds.split(ids)`. Repeated IDs stay together. This does not balance the loss across donors with unequal cell counts or guarantee class coverage. Verify labels and record the feature order, solver version, tolerance and selected penalty. Repeat with different partitions to measure split sensitivity. Reordering with a fixed partition answers a different question.

### Compare gene rankings under one change at a time

Use `cs.ranking_sensitivity(scores, design, top=50)` with a mapping from run ID to nonnegative gene importance and a table indexed by the same IDs. Record fold, seed, preprocessing, cohort and any other settings that changed. Rows must specify distinct combinations. Only pairs differing in one column are compared, using the genes shared across all runs. A seed that also regenerates the split mixes two sources of variation. Fix the partitions to isolate model randomness.

Inspect `common`, `shared`, `jaccard` and `spearman` together. Zeros and boundary ties can make a unique top list impossible. Such pairs have `supported=False` and no overlap statistic. Check units before comparing raw coefficients. Agreement in direction, agreement in ranking and evidence for a causal role are three different claims.

## Freeze and transfer

```python
clock = cs.load_clock("results/brain")  # equivalent to comparison.best()
print(clock.describe())
check = clock.check_compatibility(
    "external.h5ad", sample="mouse", details={"species": "mouse", "tissue": "brain"},
    important=["GeneA", "GeneB"], layer="X",
)
print(check)
external = clock.validate("external.h5ad", sample="mouse", layer="X")
external.publication_report("results/external")
```

If training used a named layer such as `counts`, the saved clock and its versioned package look for that layer in new data. This also applies when the study pooled cells after choosing the layer. Use `layer="X"` only if the main matrix holds the equivalent measurements, or give the new layer name. For older packages, check the original study and specify the layer explicitly if the record is missing.

The local clock averages the saved fits of the best mean-validation recipe across folds and seeds. Keep the whole study folder together. The reported outer scores belong to the selection procedure. Evaluate the pooled artifact on independent animals.

Check gene coverage, absent high-importance genes, training age range, sample IDs, species, tissue, assay and feature namespace. Metadata checks compare supplied annotations. Missing declarations remain unknown. Duplicate names are rejected. Explicit `missing_genes="zero"` treats absent genes as undetected and can change normalization. Prefer validation with the same genes masked before relying on this assumption. No automatic cross-species mapping occurs.

Use `clock.apply` for unlabelled data or native scores, and `clock.validate` for an external study with the original age column, compatible units and independent sample IDs. Validation checks the requested ID column and the original training ID column when present. Keep the same donor identifiers across studies. Different identifiers can still refer to the same animals. A single older run may lack a training roster. Verify cohort independence yourself in those cases.

Pseudobulk clocks sum query counts by their recorded rule. Supply `keep=["arm", "sex"]` to retain constant annotations or `aggregated=True` for already summed counts. When Clocksmith pools the original cells it checks that paired predictions use the same cell IDs in the same groups. For preaggregated data, verify the source cells yourself. Matching profile labels and counts alone cannot establish that the same cells contributed.

## Compare an intervention

```python
result = clock.apply("intervention.h5ad", sample="mouse", layer="X")
controls = result.predictions["arm"].eq("control")
print(result.calibration(controls, group="collection_date"))
print(result.compare("arm", "control", within=["age", "sex", "cell_type"]))
print(result.composition("arm", "control", within=["age", "sex"], cell_type="cell_type"))
result.publication_report("results/intervention")
```

Calibration leaves out one control sample at a time or all controls from the same collection group. The ledger retains failed and out-of-range cases. Comparisons remain on the native clock scale. Use the [calibration guide](acceleration.md) before interpreting scores as days.

Matched contrasts compare sample means within each stratum. Unmatched strata stay visible. One sample per arm is descriptive. With replication, Welch intervals describe uncertainty conditional on the observed composition.

Standardized contrasts use the mean control fractions on types present in every subject in the stratum. The reported coverage is the fraction of the reference mixture retained. For a clock that pools cells by type, `compare` and `composition` weight each retained type by its recorded cell count within a donor. Donors then receive equal weight. For imported profiles, supply one row per donor and cell type and set `cell_count="n_cells"`. For individual cells, omit that argument. These contrasts describe clock readings. A shift alone cannot establish causality or a change in the rate of aging.

### Bring predictions or pathway annotations

Give every observation a stable ID before combining files. Keep the donor ID in a separate column. Read IDs as text to preserve leading zeroes. Clocksmith rejects surrounding whitespace and identifiers that would merge when converted to text. A row number alone cannot establish that two clocks scored the same cell.

Use the measured age as the target. Prediction columns cannot serve as the target or sample ID. Regression uses `predicted` for both scores and contrasts. For numeric classes, Clocksmith recomputes expected age from the probabilities. It discards a leftover `expected_age` when importing either kind of model with `target="age"`.

```python
import pandas as pd

table = pd.read_csv("external-clock.csv", index_col=0)
other = cs.import_predictions(
    table, target="age", units="months", sample="mouse",
    provenance="Independent experiment A, external estimator version 2",
    classes=["3", "18", "24"], expected_ids=result.predictions.index,
)
```

For classification supply `probability_3`, `probability_18` and `probability_24` in this example. For regression supply `predicted` and omit `classes`. Use `training_samples` to check known overlaps. Imported predictions remain explicitly unverified.

### Check what counts as one observation

Suppose a clock predicts 8 and 12 months for two cells from a 10-month-old mouse. Both predictions miss by two months, but their mean is exactly right. For a regression clock, `scores()["mae"]` averages the absolute errors of the rows. `scores()["unit_mae"]` first averages predictions within each sample, then gives each sample equal weight. State which number you report.

Keep subject IDs alongside library IDs. If several libraries come from one donor, choose `sample="donor_id"`. Clocksmith checks for repeated subjects in columns named `donor`, `subject`, `animal`, `mouse` or `patient`, with or without `_id`. For other names, specify the subject column yourself. Repeated visits with different true ages need a longitudinal analysis.

For cross-validation, keep the original held-out fold for every subject in a `fold` column. Use the same assignments for your baseline. A seed alone may leave ties between equally sized groups unresolved when library versions change.

Before calling `cs.ensemble([result, other])`, attach the same sample annotations to each table by observation ID. A group difference can reverse if one file has the treatment labels backwards. Clocksmith checks that annotations match even when rows arrive in different orders. Remove model-specific notes from the input tables and keep them in the provenance record. When you supply fold labels, every sample must belong to one complete fold.

For tied class probabilities the ensemble uses the shared class order. If the components declare different orders, the ensemble uses natural order, so age 2 comes before age 10.

For gene interpretation use `cs.gene_importance`, `cs.compare_rankings` and `cs.enrich(selected_genes, gene_sets, universe=tested_genes)`. The enrichment table includes unmeasured genes and Benjamini–Hochberg adjusted Fisher tests over the supplied sets.

## Compare frozen clocks

Use two results from `clock.validate` or `cs.import_predictions` on one labelled
cohort. Both need the same observation IDs, sample column, observed ages, age
units and prediction type. Set the index to explicit cell or sample IDs.
A default row counter cannot verify pairing. For classification the class sets must match. The
reference class order resolves exact probability ties. Preserve `fold` or
`clocksmith_fold` when you import predictions from separate test folds.

```python
scores = cs.compare_clocks({"baseline": external, "candidate": other}, reference="baseline")
print(scores[["metric", "delta", "lower", "upper", "wins", "ties", "losses"]])
print(scores[["samples", "worst_sample", "worst_score"]])
```

For classification, calculate accuracy per sample and average the accuracies.
A delta of 0.01 means a gain of one percentage point. For regression, average
the predictions within each sample before taking the absolute error. A
negative delta means a smaller error. The worst sample is the first in ID
order if scores tie.

The 95% interval resamples paired samples 2,000 times by default. It treats
the fitted models as fixed and the samples as independent. A single sample
gives no interval. Shared donors or pools can make the interval too narrow.
An imported table cannot establish how training data were selected. Check
sample independence and choose a reference before looking at test performance.
The `examples/compare-clocks.ipynb` notebook runs a complete example.

## Reproduce and share

Try the [minimal study file](configuration.md#a-grouped-study) on simulated
data. For the commands below, adapt `examples/study.yaml` to the columns in
`cells.h5ad` and save it next to the data as `study.yaml`. The last two
commands require a second cohort with independent animal IDs.

```bash
clocksmith catalog
clocksmith inspect cells.h5ad
clocksmith study study.yaml --dry-run
clocksmith study study.yaml --review
clocksmith study study.yaml
clocksmith catalog --html results
clocksmith transfer results/study independent.h5ad --sample animal --check
clocksmith transfer results/study independent.h5ad --sample animal --validate
```

In Python, use `cs.read_plan("study.yaml").preview()` to check the queue and
`cs.run_study("study.yaml")` to run it. Resume from the same file in the same
environment. To rerun the saved plan, use `clocksmith study results/study/study.yaml`.
In-memory studies need an equivalent source via `--data` or the original
Python construction. Register custom factories in Python first.

| Artifact | How to use it |
|---|---|
| `catalog.html` | Browse local results and six source-linked recipes after running the catalog command. |
| `index.html`, `samples.svg`, `samples.png` | Read the results offline and reuse the sample-level figure. |
| `review.html`, `inclusion.csv`, `retention-by-group.csv` | Check every filtering decision and retention by annotation. For pseudobulk inputs also see `input-cells/`. |
| `study.yaml`, `study.sha256`, `splits.csv`, `fits.csv` | Verify the plan, identity, partitions, settings, fit time and warnings. |
| `leaderboard.csv`, `validation.csv`, `outer.csv` | Separate selection from held-out performance. |
| `samples.csv`, `predictions.csv`, `controls.csv`, `intervals.csv`, `by-group.csv` | Investigate failures and uncertainty. |
| `clock.json`, `runs/`, `model-card.md`, `versions.json`, `methods.md` | Review the local clock, evidence and reproducibility record. |

For regression, `samples.csv` includes the lowest and highest training ages for each held-out sample. Check `estimate_outside` for predictions beyond those limits and `observed_outside` for test ages beyond them. A large error within the observed age range can still arise from unusual expression or cell composition. The report retains all estimates, including extreme ones.

Reports and manifests may contain sample IDs, annotations and local paths. Review them before sharing. Existing [export restrictions](results.md) still apply. A local study does not grant permission to redistribute data or weights.
