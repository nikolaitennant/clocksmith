# Changelog

## Unreleased

### Validation and interpretation

- Compare frozen cell embeddings with summed counts and sequencing depth on the same animals. Try `validate-a-clock.ipynb` with simulated data.
- Check how often a calibration returns an age estimate, including entire groups it misses. Add split conformal prediction intervals for a fixed model.
- Choose a versioned gene list or annotation, save the retained features and compare a clock's top genes with increases and decreases in expression. Read local GMT pathway files.
- Record SHAP reference cells and check the TimeFlies panels for missing seeds or mismatched test cells.
- Use Python 3.11.5 or newer for Clocksmith and Python 3.13 for the documentation build.

### First public development version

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
