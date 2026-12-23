# Applying a clock to a new experiment

## Getting a clock

Use one you trained (its run name or folder), or one someone shared:

```bash
clocksmith export my-run -o myclock.zip --name "My clock"   # pack a run to share
clocksmith predict cells.h5ad --run myclock.zip              # use a shared archive
```

```python
run_dir = clocksmith.fetch_clock("myclock.zip")   # or a URL, with sha256="..."
```

A single archive holds weights, preprocessing, scores and a model card. Verify its SHA-256 using an independent trusted copy. Fetched clocks are cached in `~/.cache/clocksmith`. Set `CLOCKSMITH_CACHE` to move it. For ensembles, frozen scVI or numerical conversion of trusted built-in scikit-learn estimators, use the [versioned package workflow](transfer.md). Never unpickle downloaded estimators.

## Comparing groups

The usual reason to build a clock is to apply it: do the cells of a mutant, a
diet or a disease model look older than controls of the same age?

```bash
clocksmith acceleration experiment.h5ad \
    --by genotype --reference control \
    --within age sex --sample library \
    --missing-genes zero
```

This scores every cell in `experiment.h5ad` with the latest trained run (or
`--run NAME`), then compares predicted age between the groups in `genotype`.
The same from Python:

```python
table = clocksmith.predict(run_dir, cells, missing_genes="zero")
clocksmith.acceleration(
    table, by="genotype", reference="control", within=["age", "sex"], sample="library"
)
```

## What is compared

Predicted age on a new dataset is shifted by everything that differs between
it and the training data: chemistry, depth, dissection, lab. So a predicted
age is never read against the calendar. It is read against a reference group
from the same experiment, and only within cells of the same kind:

`--by` and `--reference`
: the grouping column and the group everything is compared with.

`--within`
: columns to match on. With `age sex`, a 20-day mutant female is compared
  only with 20-day control females.

`--sample`
: the column naming the animal or library each cell came from. Cells from one
  sample are not independent, so the unit of analysis is the sample's mean.
  Without it every cell counts as a unit and the intervals are far too narrow
  to support a claim; the command says so when it runs.

Fill in or remove missing group, matching or sample labels first. A missing
label cannot tell you which cells belong together. Calibration needs one
known age per reference sample and a strictly increasing mean reading across
those ages. Two ages with the same reading have no unique conversion to days.

The table has one row per stratum and group. If the strata have independent
samples, it also gives a pooled row per group. When a donor contributes
several cell types, those measurements share a donor. Clocksmith then
reports the individual strata and omits the pooled estimate. Reusing a
sample ID across treatment arms requires a paired design and raises an error.
`difference` is the group's mean predicted age minus the reference's, so
positive means older. `ci_low` and `ci_high` are a 95% interval from Welch's
t-test; with one sample a side there is no interval, and with two or three it
is wide.

## How a classifier can show a shift

The TimeFlies preset assigns a probability to each of four training ages. Two cells can have the same most likely age and different probability-weighted mean ages. Check that the clock orders independent controls correctly before interpreting a difference in those means.

## Calibrate against controls of known age

Consider a **synthetic example**. Controls aged 10, 20 and 30 days receive mean scores of 8, 13 and 18. Here, five score units correspond to ten days on the control curve. A two-unit difference between matched samples would correspond to four days on this scale, provided both scores fall within the supported range.

This conversion describes where a sample falls on the reference curve. It cannot establish a change in lifespan or the rate of aging.

```python
table = clocksmith.predict(run_dir, cells, missing_genes="zero")
fit = clocksmith.calibrate(table, table["genotype"] == "control", sample="library")
clocksmith.acceleration(
    table, by="genotype", reference="control", within=["age", "sex"],
    sample="library", calibration=fit,
)
```

```bash
clocksmith acceleration experiment.h5ad --by genotype --reference control     --within age sex --sample library --calibrate
```

Inspect `fit.slope` and `fit.r` alongside the individual reference samples. The slope describes the change in score per day in the reference group. A high correlation alone cannot show that the clock generalizes to a new experiment.

Calibration uses sample means. The software skips readings outside the observed reference range and reports how many it skipped. Report those exclusions with the comparison.

## Check transfer to the new experiment

```python
controls = table[table["genotype"] == "control"]
controls.groupby(["age", "library"])["expected_age"].mean()
```

Check that samples of different ages separate consistently across libraries, preparation batches and sexes. If control scores barely vary with age, pause the comparison and investigate the input genes and study design. Keep independent samples for testing any revised model.

## Genes the dataset lacks

Datasets processed with different annotations may have limited gene overlap.
`--missing-genes zero` treats an absent gene as undetected and logs how many genes were filled. A single missing feature can matter if the model relies on it. Check performance in controls with the same coverage. If coverage is inadequate, consider training a new clock using the genes
the two datasets have in common.
