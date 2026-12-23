# TimeFlies

TimeFlies classifies the age of a fruit fly from the RNA profile of a single head nucleus. It was developed for *Drosophila melanogaster* using the Aging Fly Cell Atlas. The [published study](https://doi.org/10.1038/s41598-026-48613-0) also investigated how the genes used for prediction vary across cell types and sexes.

## Choose an implementation

| Goal | Use |
|---|---|
| Read the study or examine the historical code | [Scientific Reports article and supplements](https://www.nature.com/articles/s41598-026-48613-0) and the [TimeFlies TensorFlow repository](https://github.com/rsinghlab/TimeFlies) |
| Train a new model with the Clocksmith recipe | The `timeflies` preset and `examples/timeflies_accuracy.py` |
| Compare cell types, sexes, gene sets and model families | The [TimeFlies notebook](notebooks.md#work-with-experimental-data) |
| Test whether predictions generalize to another library | `examples/timeflies_libraries.py` and the [grouped evaluation guide](guide/studies.md) |

The original repository evolved during and after the study. Record the revision, environment and settings for any historical run. Clocksmith implements a PyTorch recipe. A new fit has its own parameters even when the seed matches a TensorFlow run.

## Model card

| Property | Clocksmith recipe |
|---|---|
| Input | Raw counts in an AnnData matrix, with nuclei in rows and unique gene identifiers in columns |
| Reference | [Aging Fly Cell Atlas](https://doi.org/10.1126/science.adg0934), head subset |
| Outcome | Four age classes, 5, 30, 50 and 70 days |
| Model | One-dimensional CNN, three convolution blocks and two dense hidden layers in this preset |
| Prediction | A probability for each age class and the selected class for each nucleus |
| Intended use | Research on age classification and associations between gene expression and prediction |
| Distribution | Training recipe. These pages distribute no fitted parameters or study data. |

The input uses genes as channels. See [model configuration](guide/models.md) for the tensor layout. A class probability describes membership in one of the four training ages. An intermediate value calculated from the probabilities needs calibration before it can be interpreted in days.

## Inspect the recipe

```python
import clocksmith as cs

config = cs.load_config(preset="timeflies")
print(config.cnn.filters)
print(config.cnn.dense_units)
print(config.holdout.n_cells)
```

Prepare a head atlas with unique nucleus identifiers, raw counts, `age`, `sex`, `dataset` and `afca_annotation_broad`. Check the library labels and their relationship to the biological samples before splitting. The library example accepts an explicit `library` column or the original barcode format.

## Choose the test unit

**Try both without downloading an atlas.** In the [TimeFlies notebook](notebooks.md#work-with-experimental-data),
run the imports and uncomment the line containing `strict.split_demo()`. It trains
small models on CPU in a temporary folder. First a gene identifies each
library. Then a gene identifies each age across libraries. Both can give a
high score on new nuclei. Only the second has a shared age signal by design.

The reference preset uses `evaluation.library_pattern` to read the full
library suffix from original atlas barcodes when library metadata is absent.
This reports overlap without changing which nuclei are held out. Check
`shared_groups` and `group_column` in [the results table](guide/results.md#read-the-split-before-the-score).

**Held-out nuclei.** The reference script uses an 80/10/10 split and repeats model fitting with five seeds on a common test set. Nuclei from a single library can be present in different partitions. This measures performance on other nuclei from the sampled material.

```bash
python examples/timeflies_accuracy.py atlas.h5ad --recipe paper --output results/reference
```

**Held-out libraries.** The second script rotates whole libraries through validation and testing. It runs a four-age analysis and a separate three-age analysis. Check the [cohort definitions](guide/collection.md#fly-head) before comparing scores. Several libraries can share biological material.

```bash
python examples/timeflies_libraries.py atlas.h5ad --output results/libraries
```

These commands fit models. Start them from a checkout or notebook workspace with the data and compute resources available. Give each input version its own results directory. Keep the split file alongside the model and evaluation.

## Interpret the results

The notebook includes comparisons by cell type, train and test sex, model family and selected gene set. A SHAP ranking describes how a fitted model uses its inputs. [Rank stability](guide/evaluation.md) helps distinguish genes that recur across fits from those peculiar to one fit.

[Figure 4](https://www.nature.com/articles/s41598-026-48613-0/figures/4) compares age-predictive genes with expression differences in fly models of Alzheimer's disease. Estimating age in a different cohort is a separate [transfer analysis](guide/transfer.md). The notebook covers selected computational analyses. The publication describes the pathway enrichment and the independent lifespan experiment.

### What the notebook exports

The default plan uses seed 42 for each comparison. The reference series has five seeds. Set `CLOCKSMITH_REPEAT=1` to request all five for each panel. `seed-coverage.csv` lists missing or extra seeds. The notebook checks that comparisons use the same held-out nuclei for a given cell type and scoring sex. Keep `panel-manifest.json` private. It contains cell identifiers, SHAP selections when recorded, file hashes and the analysis settings. An older fit may lack the SHAP background IDs.

For the [Figure 4 design](https://pmc.ncbi.nlm.nih.gov/articles/PMC13237136/#Fig4), the notebook retains the top 50 genes for each sex and neuron type before matching. It reports higher and lower expression relative to controls separately for Aβ42 at day 20 and hTau at day 30. Read `directional-top50-seed42.csv` for individual genes and the accompanying counts file for totals. The wider top-100 screen stays in `descriptive-de-overlap.csv`. With one biological sample per arm, these cell-level comparisons are descriptive.

For a new analysis by gene type, set `features` in the first code cell with your annotation release and labels. The resulting table compares all genes, coding genes, the specified noncoding class and highly variable genes selected within training. The earlier prefix filter leaves a mixture of gene types when it removes lncRNA names. See [gene selection and direction](guide/evaluation.md#select-a-gene-panel).

The seed-42 confusion grid compares predictions across training and test sexes within each cell type. Read across a row for one observed age. See `confusion-counts-seed42.csv` for the raw counts and `lnc-membership-seed42.csv` for the genes shared by any combination of cell types under the historical name filter.

These are reanalysis tools. Exact figure reproduction requires the original training artifacts, annotation, gene lists and analysis settings. The lifespan experiment requires separate survival data.

## Citation

Nikolai Tennant, Ananya Pavuluri, Gunjan Singh, Kaitlyn Cortez, Kate O’Connor-Giles, Erica Larschan and Ritambhara Singh. [An snRNA-seq aging clock for the fruit fly head sheds light on sex-biased aging](https://doi.org/10.1038/s41598-026-48613-0). *Scientific Reports* **16**, 17434 (2026).

When reporting a new fit, cite the data source and the study. Include the software version, model configuration, split unit, seeds and any fitted transformations.
