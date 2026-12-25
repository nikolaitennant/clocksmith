# Using your own data

For an aging study, start with a count matrix, an age label and the identifier
of the biological sample that contributed each cell. In an
[AnnData](https://anndata.readthedocs.io/) file those labels belong in `.obs`.
Use the column names and units from your dataset.

```bash
clocksmith inspect my_cells.h5ad
```

Check the suggested fields against the study records. For a test on new
donors, choose the donor ID even if each donor has several library IDs.
If both `age` and `AGE` exist, specify the exact name for the age you mean.
If the barcode `AAAC-1` occurs in two libraries from one person, cell IDs
such as `D01:L1:AAAC-1` and `D01:L2:AAAC-1` distinguish the cells. Both
rows still have `donor_id="D01"`. Keep these IDs consistent across files.

The example below assumes ages in years and a raw count layer called `counts`.

```python
import clocksmith as cs

study = cs.prepare(
    "my_cells.h5ad", age="donor_age", sample="donor_id",
    units="years", layer="counts",
)
print(study.retention().head())
study.report("results/review")
```

Use `layer="X"` if the raw counts are in `.X`. Open `results/review/review.html`
and check the numbers of donors and cells against your records.

If Clocksmith reports fractional values, check how the matrix was produced.
Even tiny differences from whole numbers can trigger this check after a file
conversion. Prefer the original count layer. Never round normalised or
imputed values to create counts. For a matrix you already transformed,
use `preprocessing="manual"` and document the transformation. Pseudobulk
and sample-level expression tests require raw counts.

## Predict a numeric age

You can start with one cohort. Even if every donor has a different age,
regression can estimate age in years. This example sums raw counts per donor
and holds out whole donors. Choose enough donors for each training fold to
contain at least two different ages.

```python
baseline = study.bulk().benchmark(
    models=["ridge"], task="regression", folds=3,
    device="cpu", output="results/donor-ridge",
)
print(baseline.scores()["unit_mae"])
```

Open `results/donor-ridge/index.html`. Check the errors in `samples.csv`,
then compare with the depth control in `controls.csv`. See
[how to compare fixed models](studies.md#compare-fixed-models).

Pooling needs a single value per donor for the age and any retained batch
and sex columns. If the same donor spans technical batches, review those
records. To keep the individual cells and still hold out whole donors,
use `study.benchmark(...)` with the same options and a fresh output folder.
The model now learns from cells. The reported `unit_mae` still gives each
donor one vote after averaging its predictions.

## Start from two spreadsheets

Export the counts and annotations as CSV files. Put one cell per row in
both files. Use the same cell IDs in the first column. The order can differ.

| File | Column headings | Example row |
|---|---|---|
| `counts.csv` | `cell,gene_A,gene_B` | `c1,3,8` |
| `cells.csv` | `cell,donor,age` | `c1,01,12` |

```python
import clocksmith as cs

study = cs.prepare(
    "counts.csv", metadata="cells.csv", sample="donor", age="age", units="months",
)
print(study.check.n_samples)
print(study.retention())
study.report("results/review")
```

Check the donor count against your sample sheet and open
`results/review/review.html` before fitting. Clocksmith reads annotation
columns as text to keep IDs such as `01` and `1` distinct. If a spreadsheet
has already dropped leading zeros, recover the IDs from the original records.

For a study with enough independent donors for [grouped validation](studies.md),
start with a single model.

```python
result = study.benchmark(
    models=["ridge"], task="regression", folds=4, output="results/ridge",
)
print(result.scores()["unit_mae"])
```

This gives the mean absolute error in months after averaging predictions
within each donor. Open `results/ridge/index.html` to compare with simple
controls. Use `samples.csv` for one row per donor and `predictions.csv`
for one row per cell. When loading the sample table in pandas, use
`pd.read_csv("results/ridge/samples.csv", dtype={"donor": str}, keep_default_na=False)`.

## A cell classification example

This runs on the small human blood dataset that ships with scanpy, so there
is nothing to download:

```python
import anndata as ad
import scanpy as sc
import clocksmith

pbmc = sc.datasets.pbmc68k_reduced()
ad.AnnData(pbmc.raw.X, obs=pbmc.obs, var=pbmc.raw.var[[]]).write_h5ad("pbmc68k.h5ad")

for model in ["cnn", "logistic"]:
    clocksmith.train(
        "pbmc68k.h5ad",
        target="bulk_labels",
        model=model,
        epochs=30,
        settings={"holdout.n_cells": 140},
    )

clocksmith.runs("pbmc68k.h5ad")
```

Open `results/pbmc68k/summary.csv` to compare the two models on the same
held-out cells. Check both against the most common class and sequencing
depth alone. This example illustrates cell classification. It does not
measure age prediction on new donors.

## What is specific to the fly atlas

A few conveniences assume its conventions. None is needed on other data.

| Setting | Assumes | Otherwise |
|---|---|---|
| `data.sex`, `data.include_mixed_sex` | an `.obs` column `sex` with `male`, `female`, `mix` | ignored when there is no `sex` column; filter with `data.where` |
| `data.cell_type` | the column named in `data.cell_type_column` | set `data.cell_type_column`, or leave `cell_type: all` |
| `genes.only_lnc`, `genes.remove_lnc` | lncRNA genes named `lnc...` | leave off |
| `genes.remove_sex`, `genes.remove_autosomal` | lists of sex-chromosome and autosomal genes | point `genes.sex_genes` and `genes.autosomal_genes` at your own |
| `batch_correction.batch_column` | a column `dataset` | name your batch column |
| `preset="timeflies"` | the fly head's model and training settings | uses the dataset's own genes and classes and requests an 80/10/10 split |

## Before trusting a result on new data

Run `clocksmith eda` first and read [](checks.md). The checks there
(confounders, the depth baseline, held-out libraries or donors) matter more
on a dataset nobody has examined yet than on one that has been studied for
years.
