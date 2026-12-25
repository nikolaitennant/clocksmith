# Freeze a clock and test another cohort

Run `examples/transfer.ipynb` on CPU with the base install. It generates two cohorts, compares three ways of pooling cells, saves a versioned model and tests the reloaded clock on nine new animals. The synthetic data illustrate the workflow. Real studies need independent samples and a documented protocol.

## Start with an independent unit

Use the donor, animal or highest available independent group. Give technical replicates the same identifier. A library-level experiment supports a claim about libraries. Document whether different libraries could share animals.

```python
import clocksmith as cs

study = cs.prepare("brain.h5ad", age="age", sample="mouse", units="months",
                   preprocessing="raw", layer="X")
pool = cs.pooling_benchmark(study, task="regression", folds=4,
                            seeds=[42, 11, 1], max_cells=256, genes=256,
                            output="results/pooling")
print(pool.scores)
```

Each fit uses a fixed subset of cells per sample, drawn without replacement up to the cap. Feature selection uses training cells. The linear baseline works on log-normalized sums. Two gated neural models use either a uniform mean or learned attention over cells. All three contribute one prediction per sample for each test fold. The networks select the epoch using validation loss. The exported tables average seeds before comparing samples. A bootstrap interval here describes the tested samples conditional on those fitted models. It cannot capture all uncertainty from refitting.

Review `pooling.csv`, the three prediction tables and `selection.json` for folds, genes and selected epochs. Choose an explicit validation strategy before training large studies. The pooling experiment does not provide deployment weights. Use an ordinary grouped study for the clock you will carry forward.

## Save a complete model

Before sharing an archive, compare its predictions with the original fit on
the same inputs. Older scikit-learn models can use multiclass one-vs-rest
or binary multinomial probabilities. The numerical archive cannot represent
those rules, so export stops for those fits. If you already shared one,
check the class probabilities against the original run before using it again.

Below, the model family is fixed in advance. The clock averages the saved fold fits. A separate training cohort is required for model selection if the final evaluation cohort must stay untouched.

```python
fit = study.bulk().benchmark(models=["ridge"], task="regression", folds=4,
                             output="results/brain-study")
digest = cs.package_clock(
    fit.best(), "models/brain-v1", name="Brain", version="1", units="months",
    species="mouse", tissue="brain", citation="Internal protocol 1",
    license="Private research only", description="Whole-mouse pseudobulk",
    trust_local_estimator=True,
)
print(digest)
```

Choose a new folder per version. Each `fit-NNN.zip` holds the model and preprocessing for one fit. `pretrained.json` records the members, weights, SHA-256 digests, target, age units and model card. `SHA256SUMS` supports local checks. Keep the original study and its split files in your private research archive.

Only pass `trust_local_estimator=True` for your own trusted local files. Conversion loads a local estimator and exports numeric arrays for built-in linear, ordinal and forest models. Packages omit pickled estimators, training rosters and raw cells. Inspect metadata, labels, gene identifiers, model privacy, citations, dataset terms and permission to redistribute weights before sharing. A versioned folder can stay entirely local. The six [research recipes](collection.md) have no public weight downloads.

For remote distribution, put the manifest and archives together on HTTPS and give recipients the manifest digest through a trusted channel. Pass the full URL ending in `pretrained.json` and `sha256=digest` to `cs.load_pretrained`. A checksum verifies the bytes against that digest. It cannot establish who supplied it or whether a model suits a study. Prefer a local copy for private data.

## Use a frozen scVI transform

Install the `batch-correction` extra for fitting. Name the technical batch explicitly and ensure each training fold contains every batch. Keep an uncorrected comparison on identical partitions.

```python
adjusted = cs.prepare("brain.h5ad", sample="mouse", age="age", batch="batch",
                      units="months", preprocessing="scvi", layer="X")
trained = adjusted.benchmark(models=["gated_mlp"], folds=4, task="regression",
                             correction={"portable": True}, output="results/adjusted")
print(trained.best().check_compatibility("controls.h5ad", sample="mouse"))
```

With `portable=True` (default), Clocksmith fits scVI separately on training cells for each fold and seed. It stores a numerical encoder and decoder for the supported scVI architecture, checks the transformation against the native decoder on training controls, and uses this same transformation to fit the clock and score queries. It decodes the posterior mean latent vector under each training batch and averages the results. This deterministic calculation differs from averaging decodes of sampled latent vectors in [scVI](https://docs.scvi-tools.org/en/stable/user_guide/models/scvi.html).

Give the frozen clock raw counts in the original gene namespace. A new batch label and scvi-tools are unnecessary for inference. Every encoder gene is required even when the final predictor uses only a subset. Missing genes, fractional counts and unsupported encoder architectures raise errors. A previously corrected layer alone cannot transform future raw counts. To reproduce a historical Monte Carlo analysis, set `batch_correction.portable=false` and keep the original layer with the run. A fresh portable fit is required to export it. See [batch confounding](checks.md) before interpreting differences.

## Which coefficients are missing?

If you have a published linear equation, you can check its inputs before
downloading a full expression matrix. Give each row a unique gene ID and
each column a fit on the same scale. Remove the intercept.

```python
import pandas as pd
import clocksmith as cs

weights = pd.DataFrame(
    {"fold_1": [9, -1, 0], "fold_2": [-9, 0, 1]}, index=["A", "B", "C"]
)
panel = cs.coefficient_coverage(weights, available=["B", "C"])
print(panel["matched_genes"], panel["active_genes"])  # 2 of 3
print(panel["coefficient_coverage"])  # 0.1
print(panel["missing_shares"])  # {"A": 0.9}
```

Here the panel contains two of the three active genes but only 10% of
the absolute coefficient weight. The signs for A differ between fits.
Taking magnitudes first keeps both contributions visible. The calculation
sums across fits, so larger coefficients carry more weight.

When loading a coefficient table, preserve identifiers such as `01` and
select only the model columns. In this file the intercept is named `const`.

```python
table = pd.read_csv("weights.csv", dtype={"gene": str}, keep_default_na=False)
weights = table.set_index("gene").drop(index="const")[["fold_1", "fold_2"]]
```

Use the same identifiers on both sides. Keep true zero measurements and
exclude unmeasured features inserted as placeholders. A gene participates
if any fit gives it a nonzero coefficient. Even a zero-weight gene can
affect normalization. Coefficient coverage alone cannot determine whether
an assay is suitable or how much predictions will change.

## Would the new panel change the clock?

Even one missing gene can matter. When a clock normalizes counts to a fixed
total, losing a gene changes the scale of the remaining inputs too. Use the
original grouped benchmark and just the gene names from the new assay.

```python
import anndata as ad

target = ad.read_h5ad("controls.h5ad", backed="r")
try:
    paired = fit.panel_sensitivity(target.var_names)
finally:
    target.file.close()

print(paired[["estimate", "panel_estimate", "abs_shift", "mae", "panel_mae"]].mean())
print(paired.nlargest(5, "abs_shift"))
```

Each row represents one held-out sample. Clocksmith reuses the model chosen
on validation data in that fold, including its seeds and ensemble weights.
It removes unavailable columns before applying the saved preprocessing.
The original study folder and fits must still be available. A distributed
model alone lacks the source samples needed for this check.

Compare `abs_shift` with the change in absolute error. The average error can
stay steady even when individual predictions move in opposite directions.
Review `panel_estimate_outside` for estimates beyond that fold's training
ages. For a classifier, check `flip_rate` and `probability_shift`, the mean
total variation distance between the two sets of class probabilities.

`empty_cells` counts rows with no expression in the retained genes of at
least one selected fit. They stay in the comparison. If a whole sample
loses support for any fit, the check stops. Frozen scVI requires its full
encoder panel and cannot use this simulation.

A small shift only describes these source samples. For a large shift,
consider training on the shared genes and repeating validation. Keep an
independent cohort for the final test, especially if the result influences
your choice of genes or model.

## Validate before evaluating a treatment

```python
clock = cs.load_pretrained("models/brain-v1", sha256=digest)
check = clock.check_compatibility("controls.h5ad", sample="mouse", layer="X",
                                  details={"species": "mouse", "tissue": "brain"})
print(check)
```

Two numbers help you spot a gene mismatch. `coverage` is the fraction of
required genes present by name. `zero_model_profiles` counts rows with no
expression in any matching clock gene. A row can contain plenty of RNA in
other genes and still contribute no signal to the clock. Check the organism,
gene identifiers and count layer before interpreting those predictions.

Pass `important=["gene_A", "gene_B"]` to check your genes of interest against
the missing model genes. Clocksmith matches exact identifiers. Resolve aliases
and duplicated symbols against your annotation before transfer. Missing genes
stop prediction by default. Use `missing_genes="zero"` only if treating the
absent features as undetected is justified. Each fit still needs a matching
gene and some measured expression when filling gaps.

Compare the sample roster with the original study yourself. Local studies check known sample IDs before applying the minimum cell count. A distributed package omits that roster. Check for renamed animals, repeated libraries and previously used controls. Review age support, units, assay, sex, tissue, scale and missing genes.

If the query has more than one expression source, specify which one to use in
both the check and the validation. Set `layer="X"` for the main matrix,
`layer="raw"` for AnnData's raw matrix or use a named layer such as
`layer="counts"`. Confirm that it contains the values the clock expects.

### Check how many samples contribute

For a pseudobulk clock, start with the individual cells and their sample IDs.
Clocksmith pools them using the training rule. A sample can lose just one cell
type or disappear entirely when a group falls below the minimum cell count.

```python
if "aggregation" in check:
    pooling = check["aggregation"]
    if not pooling["preaggregated"]:
        print("Samples retained", check["samples"], "of", pooling["input_samples"])
        print("Profiles retained", check["rows"], "of", pooling["input_profiles"])
        print("Cells excluded", pooling["excluded_cells"])
```

If you already summed raw counts, use `aggregated=True` in both calls
(`--aggregated` on the command line). Supply one row per sample, or one
per sample and cell type for a clock trained that way. Include the number of
cells behind each row in `n_cells` when the saved minimum is greater than one.
The report cannot infer how many samples you discarded before supplying these
rows. Record those exclusions separately.

### Score the same inputs

```python
test = clock.validate("controls.h5ad", sample="mouse", layer="X",
                      details={"species": "mouse", "tissue": "brain"})
print(test.scores())
print(test.publication_report("results/external"))
```

Or check a local version and write the report from a terminal.

```bash
clocksmith transfer models/brain-v1 controls.h5ad --sample mouse --layer X --check
clocksmith transfer models/brain-v1 controls.h5ad --sample mouse --layer X --validate --output results/external
```

Use a separate report folder per cohort. You can refresh a report with the
same predictions and add analyses. If the input, existing results or exported
tables change, choose a new folder. Re-run `validate` after changing a
prediction table so the sample summaries agree with the exported readings.

Decide the error threshold, simple comparator, age ordering and required strata before inspecting results. Report sample-weighted metrics alongside cell-weighted ones. Examine each sex and study separately. If controls fail, stop the treatment analysis and audit gene mapping, missing features, depth and cell composition. Any cohort used to choose a repair becomes development data. Reserve a fresh cohort for the next validation.

## Do individual predictions help?

Suppose your new cohort is older than the training animals. A clock that
gives every animal the same older age could beat the training median.
For a regression clock, compare its predictions with assigning everyone
the mean of its predictions in this cohort.

```python
samples = test.tables["samples"]  # One row per mouse from clock.validate
observed = samples["observed"].astype(float)
estimate = samples["estimate"]
individual_mae = (estimate - observed).abs().mean()
shared_mae = (estimate.mean() - observed).abs().mean()
print("Individual error", individual_mae)
print("Shared prediction error", shared_mae)
print("Error saved per mouse", shared_mae - individual_mae)
```

Positive savings mean the individual estimates reduced absolute error.
For example, if the clock misses by 4 months and the shared prediction
misses by 5, the saving is 1 month per mouse. With only one mouse the
two predictions are identical by construction.

This is a retrospective check. The shared prediction depends on the mix
of animals in this cohort. Calculate it before splitting results by
observed age. For a prospective comparison, fix the reference age in
advance using independent, comparable controls. Check uncertainty and
signed errors before interpreting small differences.

## Do errors cancel across ages?

One mouse estimated six months too old and another six months too young
give a mean error of zero. Their mean absolute error is six months.
Choose the age bands before scoring and check how many animals fall in each.

```python
print(test.age_errors())
print(test.age_errors(cuts=[6, 12]))
```

The second call groups animals by observed age in months. An animal
aged exactly six months enters the middle band. Only occupied bands
appear. Each animal contributes one mean prediction regardless of how
many cells it supplied. Positive `mean_error` means the clock read too old.
`mae` measures how far it missed in either direction.

Grouped study reports and transfer
reports with numeric ages show both measures alongside the number of
sample estimates above, below or equal to the recorded age. These counts
use unrounded sample means. To save a particular breakdown, call
`test.age_errors(cuts=[6, 12]).to_csv("by-age.csv", index=False)`.

If your file has one site per animal, keep the column when pooling.

```python
test = clock.validate("controls.h5ad", sample="mouse", layer="X", keep=["site"])
print(test.age_errors(cuts=[6, 12], by="site"))
```

The summary leaves predictions unchanged. An age trend in the
errors can arise when predictions cluster toward the center of the age
range. It does not establish faster or slower biological aging.

## Does the clock recognise the site?

Imagine two sites with animals aged 4 and 6 months at one site, and 14
and 16 months at the other. A clock that always predicts 5 at the first
site and 15 at the second misses by just one month on average. It gives
the same age to both animals at each site.

Use `compare_shared=True` to check how much individual estimates help
within each site. Clocksmith repeats the [shared prediction calculation](#do-individual-predictions-help)
separately for each site's samples.

```python
import pandas as pd
import clocksmith as cs

estimates = pd.DataFrame({
    "animal": ["a", "b", "c", "d"],
    "site": ["west", "west", "east", "east"],
    "age": [4, 6, 14, 16],
    "predicted": [5, 5, 15, 15],
})
result = cs.import_predictions(
    estimates, sample="animal", target="age", units="months", provenance="simulation",
)
print(result.age_errors(compare_shared=True))
print(result.age_errors(by="site", compare_shared=True))
```

| Reference | Shared prediction | Shared error | Clock error | Error saved |
|---|---:|---:|---:|---:|
| All animals | 10 | 5 | 1 | 4 |
| West | 5 | 1 | 1 | 0 |
| East | 15 | 1 | 1 | 0 |

All values are in months. A positive `mae_saved` means individual estimates
reduced mean absolute error compared with the shared prediction. The apparent
four-month advantage disappears within sites.

Check `mean_error` alongside `mae_saved`. Suppose the true ages are 20 and
30 months and the clock predicts 5 and 15. It gets the order right. Yet
the individual estimates and a shared guess of 10 both miss by 15 months
on average. Zero savings alone cannot tell you whether the clock can rank
animals by age.

Choose the study population and sites before examining errors. With
`cuts=[6, 12]`, the shared prediction stays fixed across age bands within
each site. Filtering the input to older animals first would change that
reference and answer a different question.

### Could the clock be recognising a batch?

Two sites might both have a batch labelled `1`. Keep the site and batch
together when they identify a processing group. Pass both names to `by`.

```python
import pandas as pd
import clocksmith as cs

data = pd.DataFrame({
    "donor": list("abcdefgh"),
    "site": ["west"] * 4 + ["east"] * 4,
    "batch": [1, 1, 2, 2] * 2,
    "age": [30, 40, 70, 80, 70, 80, 30, 40],
    "predicted": [35, 35, 75, 75, 75, 75, 35, 35],
})
result = cs.import_predictions(
    data, sample="donor", target="age", units="years", provenance="simulation",
)
print(result.age_errors(by="site", compare_shared=True))
print(result.age_errors(by=["site", "batch"], compare_shared=True))
```

At both sites, the clock misses by 5 years on average. Giving everyone at
the site the same estimate of 55 misses by 20 years. The apparent 15-year
saving disappears within batches. The two donors in each batch received
identical predictions.

With one grouping column the result uses `group`. With several, the
result keeps their names. Each donor must have one value for each field.
A group of one gives zero savings by construction. With age cuts, add
`samples` across the group's age bands to find how many donors set its
reference. A single donor in one band can still be compared with that
larger group. Check that ages vary enough within each group to assess
the clock.

### Does the improvement hold at each age?

Use `shared_by` in place of `by` for one row per occupied age band across
sites. Clocksmith calculates
one reference per site and batch using **all** ages, then averages the
errors in each band with one vote per donor. It does this even when
groups have different sizes.

```python
bands = result.age_errors(cuts=[50], shared_by=["site", "batch"])
print(bands[["age_band", "samples", "singletons", "mean_error", "mae_saved"]])
```

In the example above, both bands contain four donors and both save zero
years. `singletons` counts donors alone in their site and batch across all
ages. Their individual and shared predictions are necessarily identical.

A negative `mae_saved` means individual predictions did worse than the
group reference in that band. The signed `mean_error` answers a different
question. A positive value means the clock overestimated age on average.
Check [age overlap](checks.md#do-the-sites-cover-comparable-ages) before
attributing differences between bands to age. The shared prediction uses
the evaluation cohort, so it cannot serve as a prospective prediction for
a new donor.

## Check whether calibration helps

Suppose three animals are 2, 5 and 8 months old. A clock predicts 4, 5
and 6 months. Its average signed error is zero because the two misses
cancel. A correction that gives 3, 6 and 9 months reduces the mean
absolute error from 1.33 months to 1 month, yet it overestimates every
age. Both versions rank the animals in the same order.

Check absolute error, signed error and age bands together. To test a
correction on another study, fit and choose it using only the development
data. Keep it fixed when you score the new samples.

A curve can appear accurate if it drops difficult samples. Use a separate cohort of known controls to check how often a calibration returns an estimate. With a collection date per animal, exclude all animals from the same date together.

```python
test = clock.validate(
    "controls.h5ad", sample="mouse", layer="X", keep=["condition", "date", "sex"]
)
controls = test.predictions["condition"].eq("control")
review = test.calibration(controls, group="date", by="sex")
print(test.tables["calibration_summary"])
print(test.tables["calibration_groups"])
print(test.tables["control_order"])
test.publication_report("results/calibration")
```

Supply the appropriate observation columns in your data. Omit `by` for a pooled age-order check. Omit `group` to hold out one independent sample at a time. A repeated reading is still part of the same sample.

- **Native** uses the mean reading for each sample. **Linear** fits age as a function of that reading and may extrapolate. **Bounded** inverts a monotone reference curve within its supported range. Both fits leave out the group being scored.
- **Coverage** counts every eligible sample. Inspect missing and partially supported groups. A missing estimate has no measurable prediction error.
- **Matched group MAE** averages absolute errors on the same samples for every method, first within each group and then across groups with at least one shared sample. Check the denominator alongside the error. An empty comparison stays blank.
- **Control order** compares the mean native reading at successive ages within each stratum. Increasing means are a diagnostic. They do not establish treatment effects.

Choosing a calibration on this cohort makes it development data. Keep a separate cohort to test the chosen procedure.

## Put intervals on individual predictions

For a single fixed model, set aside independent calibration animals before training or choosing any transformation. Import their readings and those of new animals together. Only calibration animals need known ages.

```python
import pandas as pd
import clocksmith as cs

readings = pd.read_csv("readings.csv", index_col="id")
result = cs.import_predictions(
    readings, target="age", sample="animal", units="months",
    provenance="Frozen ridge model, independent cohort, v1",
)
intervals = result.prediction_intervals(
    readings["role"].eq("calibration"), coverage=0.90
)
print(intervals[["sample", "estimate", "lower", "upper"]])
result.publication_report("results/intervals")
```

Include a numeric `predicted` column. Clocksmith takes one absolute error per calibration animal, using its mean reading. For target coverage *p* and *n* calibration animals it takes the error at rank ⌈(*n* + 1) *p*⌉ in ascending order. At 90% this needs at least nine animals even to yield a finite interval. More calibration data usually give a more useful estimate.

[Split conformal prediction](https://arxiv.org/abs/2107.07511) targets marginal coverage under exchangeability. It gives no guarantee for a specific animal, subgroup or new experimental setting. Do not pool cross-validation predictions, fit an age mapping on these calibration animals or treat cells as independent animals. The worked example in `validate-a-clock.ipynb` uses separate simulations for the two exercises.
