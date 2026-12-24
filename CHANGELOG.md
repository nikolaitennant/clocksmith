# Changelog

## Unreleased

- Check subject IDs when scoring and comparing external predictions. Multiple libraries from one donor can no longer count as independent samples when Clocksmith recognises the donor column.
- Show points earned across each original gene list alongside agreement among measured genes. The existing `agreement` column keeps its definition.
- Keep the evaluation cohort separate from the run selected by `evaluate best`. Check for copies of the training matrix and use the saved expression layer for prediction, including in versioned packages. Override it with `--layer` when the query uses another name.
- Verify the dataset and cell filters before ranking runs. Resumed searches check their settings, split and inputs. Extending a random or TPE search continues its sequence of trial seeds.
- Flag disconnected age and batch groups. Grouped studies and gene trajectories check whether multiple retained samples represent a single subject. Matched comparisons with repeated subjects across strata now omit the pooled interval and estimate.
- Use recorded cell counts in composition controls and contrasts after pooling by cell type. For imported cell-type profiles, pass the counts column with `cell_count`.
- Restore links to local notebooks, examples and guides in the installed HTML catalog.
- Check the expression layer and sample count before scoring a new cohort. Pseudobulk clocks check the grouping and minimum cell count, and report how many samples and profiles remain. Use `--aggregated` for pre-pooled rows.
- Reject scores with incomplete predictions, conflicting class probabilities or samples split across folds. Transfer reports check the current predictions against their summaries and protect existing study results.
- Run the TimeFlies notebook's CPU simulation to see how recognising a library can look like predicting age.
- Read the test and validation units, weighting and group overlap alongside scores. The TimeFlies preset can read library IDs from atlas barcodes.
- Use a new dataset name when changing how cells are grouped. Incompatible saved splits now stop training. Rescoring checks the original input signature, and runs with a changed split fingerprint no longer compete for `best`.
- Check a new gene panel with `fit.panel_sensitivity(genes)`. Replay the original held-out samples and see how much each prediction moves, alongside the change in error.
- Reject a misspelled missing-gene policy, duplicate observation or gene IDs and attempts to fill a model's entire input with zeros when genes are absent. The transfer check now counts rows with no expression in matching genes.
- Reject ambiguous gene ranking files before comparing lists. Duplicate score columns, shifted rows and padded gene IDs can change which genes rank highest.
- Preserve donor IDs such as `01` and `1` in CSV and TSV annotations. Reject duplicate headers and extra fields that could shift labels onto the wrong cells. If you used numeric-looking IDs, check the donor count against your original records before interpreting older runs.
- Keep logistic regression strength, Matrix Market loading and cached gene scores consistent across newer scikit-learn, SciPy and pandas versions.

## 0.3.0

### Check what a clock learned

- Compare predictions with controls that use only training ages, batch, sex or both metadata fields. The report shows when a control had to fall back to a broader group.
- Save donor assignments for tuning with `inner_folds` and check how predictions change when training rows are reordered. Pass the saved splits to the estimator explicitly.
- Check which features fall outside the training range. For regression, the report also flags ages and estimates outside each fold's training ages. Errors still use the original values.
- Compare gene rankings between runs that differ in one recorded setting. The comparison flags ties that prevent an unambiguous choice of the top genes.

### Upgrading an existing study

**Rerun explanations before comparing gene lists across versions.** Linear and ordinal models now use the full recorded SHAP background. Trees use interventional SHAP with that background. The next explanation rebuilds earlier caches. Keep a copy of the original rankings, version and background if you need to reproduce an earlier analysis.

- Preserve single-precision importance scores across CSV reloads and recompute scores if the file has changed.
- Require SHAP 0.47 or later for explanations and notebooks, and XGBoost 3.2 or later for the optional XGBoost models.
- Check sample and observation IDs, fold membership, annotations and training overlap before combining predictions. Resolve class ties consistently across clocks.
- Reject nonfinite ages and prevent prediction columns from being used as targets or sample IDs. Imported regression contrasts use the prediction even if the input contains an old expected age.
- Treat near-equal gene expression values consistently when scoring trends and omitting samples. The interactive chart now uses the reported endpoint effect.

## 0.2.0

- Choose fixed gene lists in one study, compare them with expression changes and test their age trends on another cohort. The validation notebook now includes an interactive gene report.
- Check gene mapping, coverage and the influence of individual samples. Marker checks now count affected samples as well as cells.
- Require an equal number of cells per sample in pooling experiments with `equal_cells=True`. Save the counts for every fold.
- Accept sample tables whose grouping column has the same name as the index.

## 0.1.0

### Validation and interpretation

- Compare frozen cell embeddings with summed counts and sequencing depth on the same animals. Try `validate-a-clock.ipynb` with simulated data.
- Check how often a calibration returns an age estimate, including entire groups it misses. Add split conformal prediction intervals for a fixed model.
- Choose a versioned gene list or annotation, save the retained features and compare a clock's top genes with increases and decreases in expression. Read local GMT pathway files.
- Record SHAP reference cells and check the TimeFlies panels for missing seeds or mismatched test cells.
- Use Python 3.11.5 or newer for Clocksmith and Python 3.13 for the documentation build.

### Getting started

Clocksmith is a Python toolkit for building, interpreting and evaluating aging clocks from single-cell and single-nucleus RNA sequencing data.

- Inspect AnnData inputs for repeated profiles, inconsistent labels and confounding between sample source and age. Save a record of any filtering decisions.
- Train on cells or aggregate counts by sample. Hold out entire donors or libraries and compare models on the same splits.
- Run a queue of experiments, resume completed runs and keep fitted preprocessing alongside each model.
- Compare gene rankings across fits, inspect SHAP attributions and evaluate prediction errors per sample.
- Apply a frozen model to a second cohort, check its gene coverage and calibrate predictions using matched controls.
- Use the Python API, command line or JupyterLab notebooks on macOS, Windows and Linux.

### Working with TimeFlies

The [TimeFlies repository](https://github.com/rsinghlab/TimeFlies#research-revisions) documents the TensorFlow research code and its later installable package. Clocksmith provides a separate PyTorch training recipe and a notebook covering selected analyses from the study.

Use the matching TimeFlies revision to load historical Keras models. To fit a new model in Clocksmith, run `clocksmith init --preset timeflies`, review the configuration and save a new split with the run. Changing implementations, preprocessing or the held-out sample changes the experiment.
