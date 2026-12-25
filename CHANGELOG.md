# Changelog

## Unreleased

## 0.5.1

### Who should recheck earlier results?

If several libraries came from one donor, rerun the affected analysis with
the donor as the sample ID. Rebuild any splits that put one donor in more
than one group. Save the new results in a separate folder. If a tie crossed
the cutoff for a gene list, choose a cutoff that keeps tied genes together.

For older multiclass one-vs-rest or binary multinomial logistic exports,
compare probabilities with the original fit before reuse. Updating Clocksmith
does not repair an existing archive.

### Changes

- Check donor identity before pooling or testing expression. External
  validation also checks the original training ID column when available.
- When Clocksmith pools cells, paired comparisons now check that the same
  cells contributed to each group. For preaggregated inputs, verify the
  original cell IDs separately.
- Give tied genes their average rank. Withhold overlap statistics when ties
  cross the cutoff and reject ambiguous fixed panels. Check nonnegative
  importance values before averaging over outputs.
- Refuse numerical export when a logistic model's probability rule would
  change in the archive.
- Add a runnable grouped study configuration and show how to pair cell and
  pseudobulk errors by animal.
- Group gene analysis, batch correction, clock archives, reports and
  external validation into packages. Existing public imports still work.

## 0.5.0

### Comparing clocks on the same samples

- Check age overlap across sites before training with `age_overlap`. Each
  sample counts once and empty age bands remain visible.
- Use `age_errors(shared_by=["site", "batch"], cuts=[50])` to compare
  individual predictions with each group's mean across age bands.
  Numeric age reports show how often the clock overestimated or
  underestimated age alongside signed and absolute errors.
- Use `age_errors(compare_shared=True, by="site")` to check whether individual
  estimates improve on one shared prediction per site. Pass
  `by=["site", "batch"]` to check within each site's processing batches.
- Fit ordinary least squares with `linear` and `task="regression"`. Existing
  regression studies using `logistic` still work.
- Pass completed grouped studies to `compare_clocks` to compare held-out
  predictions on the same samples. Reports explain when test scores
  measure model selection.
- Start the build-a-clock notebook with a numeric-age baseline. Pooling
  errors now identify the conflicting annotations.
- Refresh the version in editable installs when `uv sync` sees a new commit or tag.

## 0.4.1

### Comparing clocks with simple controls

If you used grouped controls in 0.4.0, rerun the study in a new folder
with the same splits before drawing conclusions about the clock's advantage.
Keep the original report for comparison.

- Standardize depth, batch and cell composition controls within each training
  fold. This changes the control predictions in grouped studies. In the demo,
  sequencing depth alone now predicts age more accurately than the clock.

### Checking inputs and predictions

- List available matrices in `clocksmith inspect`, including the main `X`.
- Preserve numeric ages when scoring samples and reject invalid prediction
  types and observations outside the declared classes.
- Check which genes account for missing weight in a linear clock with
  `coefficient_coverage`. Supply the coefficient table and measured gene IDs.
- Compare signed and absolute errors by observed age and study group with
  `TransferResult.age_errors`. Each independent sample counts once.

## 0.4.0

### Try a clock and read the results

- Run `clocksmith demo` with the base install. It fits a ridge clock on 18 simulated animals and writes a local report. Run `clocksmith` for help.
- Compare held-out performance with simple controls at the top of each grouped report. The report explains the units, weighting and which direction is better.
- See the original cell filters and the number of cells that contributed to pooled profiles in `methods.md`. Earlier drafts could omit the filters applied before pooling.
- Open the TimeFlies notebook to see how recognizing a library can look like predicting age. The preset can also read library IDs from atlas barcodes.
- Follow the installed catalog links to local notebooks, examples and guides. The contributor guide maps the new `cli/` and `pipeline/` packages. Public imports stay the same.

### Check the inputs and the split

- Preserve IDs such as `01` and `1` in annotation tables. Reject malformed rows, duplicate headers and ambiguous age or sample fields, including names that differ only in case.
- Flag disconnected age and batch groups. Check for repeated subjects in grouped studies, external scores and gene trajectories. Omit pooled estimates for matched comparisons that reuse subjects across strata.
- Use original cell counts for composition controls and contrasts after pooling by cell type. Supply `cell_count` when importing pooled profiles.
- Verify the data, filters and split before ranking or rescoring runs. Resumed searches check their settings and inputs, and extending a random or TPE search continues its sequence of trial seeds.
- Keep model penalties, Matrix Market loading and cached gene scores consistent across supported scikit-learn, SciPy and pandas versions.

### Test transfer to new samples and gene panels

- Keep external queries separate from model selection. Check for copies of the training matrix, preserve the saved expression layer and check the grouping and minimum cell count for pooled clocks. Use `--layer` to change the layer name or `--aggregated` for pre-pooled rows.
- Reject incomplete predictions, conflicting probabilities, samples split across folds and inconsistent transfer summaries. Protect existing study results when writing transfer reports.
- Use `fit.panel_sensitivity(genes)` to replay held-out predictions with a smaller gene panel. Transfer checks report rows with no expression in matching genes and reject completely missing panels, duplicate IDs and unknown missing-gene policies.
- Reject ambiguous ranking tables. Compare agreement across the original gene lists as well as among measured genes. The existing `agreement` column keeps its definition.

### Upgrading an earlier study

If donor IDs looked numeric, check the donor count against the source records before interpreting earlier scores. When the grouping or inputs change, use a new study folder or dataset name and regenerate the splits. Keep the original results for comparison.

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
