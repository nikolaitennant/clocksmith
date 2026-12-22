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

## Validate before evaluating a treatment

```python
clock = cs.load_pretrained("models/brain-v1", sha256=digest)
check = clock.check_compatibility("controls.h5ad", sample="mouse", layer="X",
                                  details={"species": "mouse", "tissue": "brain"})
print(check)
```

Compare the sample roster with the original study yourself. Local studies can check known sample IDs. A distributed package deliberately omits that roster. Check for renamed animals, repeated libraries and previously used controls. Review age support, units, assay, sex, tissue, scale and missing genes. For a pseudobulk clock, supply cells with the sample column or pass `aggregated=True` with correctly pre-aggregated input.

```python
test = clock.validate("controls.h5ad", sample="mouse", layer="X")
print(test.scores())
print(test.publication_report("results/external"))
```

Or check a local version and write the report from a terminal.

```bash
clocksmith transfer models/brain-v1 controls.h5ad --sample mouse --layer X --check
clocksmith transfer models/brain-v1 controls.h5ad --sample mouse --layer X --validate --output results/external
```

Decide the error threshold, simple comparator, age ordering and required strata before inspecting results. Report sample-weighted metrics alongside cell-weighted ones. Examine each sex and study separately. If controls fail, stop the treatment analysis and audit gene mapping, missing features, depth and cell composition. Any cohort used to choose a repair becomes development data. Reserve a fresh cohort for the next validation.
