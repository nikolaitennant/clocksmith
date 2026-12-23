# Changelog

## Unreleased

- Show which held-out regression estimates and observed ages fall outside the ages used to fit each fold. Keep the original values when calculating error.

- Reject inconsistent annotations and samples split across folds when pooling predictions. Resolve ties consistently when clocks list classes in different orders. Check for training overlap when numeric sample IDs have been read as floats.

- Use the regression prediction for age contrasts even if an imported table still includes an old expected age. Prevent prediction fields from being used as observed ages or sample IDs.
- Check sample IDs before grouping, require explicit observation IDs for ensembles and keep training overlap flags when pooling clocks. Reject nonfinite ages when scoring regression.

- Require XGBoost 3.2 or later in the optional XGBoost extra to avoid failures when saving models with recent scikit-learn versions.
- Require SHAP 0.47 or later for the explanation and notebook extras. Explain how to resolve an incompatible XGBoost model reader.
- Preserve gene importance scores across CSV reloads, including when SHAP returns single-precision values.
- Recompute gene importance if the CSV has been edited or replaced since the corresponding SHAP values were saved.

- Use the full recorded SHAP background for linear and ordinal models. Switch trees from path counts to interventional SHAP with that background. Recompute cached explanations on the next call. Earlier rankings may change.

- Fix spurious gene trends, reversals and changes in agreement when equal expression values differ only by floating-point roundoff. The interactive chart now uses the reported endpoint effect.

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
