# Six aging clock recipes

Each recipe specifies a model, source data and test assignment. The two fly-head examples use overlapping cohorts. The other examples use different tissues, species and tasks. A model trained with one recipe needs a separate evaluation before use in another cohort.

## Compare test designs

| Recipe | Observation | Test unit | Outcome |
|---|---|---|---|
| TimeFlies | Fly head nucleus | Library | Four age groups |
| LateBloomer | Fly head nucleus | Library | Three age groups |
| BrainWave | Fly brain cell | Library | Five age groups |
| EarlyBird | Worm cell | Time course | Five age groups |
| HickoryDickory | Mouse brain cell | Mouse | Age in months |
| PeterPan | Naked mole-rat skin cell | Animal | Young or aged |

Report both per-cell and per-sample estimates. A large library can otherwise dominate the comparison. For classification, calculate accuracy within each unit and then average those values. For mouse regression, first average predictions within each mouse, then calculate mean absolute error in months. Check a baseline that uses sequencing depth alone.

### Fly head

**TimeFlies** trains a convolutional network on raw counts. Six fixed folds hold out one test and one validation library per age and sex. Each retained library is tested once. This design excludes the single mixed-sex library because it has no comparable replicate. A library is a sequencing unit. Check whether it represents independent biological material.

**LateBloomer** uses the three older age groups from the Aging Fly Cell Atlas with matched library assignments. Restricting the ages changes the classification task. The two designs cannot isolate the effect of a single preprocessing decision.

The [paper](https://doi.org/10.1038/s41598-026-48613-0) comparison uses a separate cell-level split. Reusing the same test cells across random seeds estimates training variability. Assess transfer with independent samples. Keep the split fixed when comparing raw counts and transformed expression, fit the transformation on training cells only and record its decoding settings. See [portable transforms](transfer.md).

Run from a checkout with the original counts. Use separate results directories when changing a split, input or version. The original head file requires age, sex, dataset and cell-type labels. The library script accepts `.obs.library` or recovers the library from the suffix of the nucleus barcode.

```bash
python examples/timeflies_accuracy.py atlas.h5ad --output results/benchmark --recipe paper
python examples/timeflies_libraries.py atlas.h5ad --output results/libraries
```

### Four further pilots

- **BrainWave** uses [Davie fly brain, GSE107451](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE107451). From the 57k annotated count matrix use ages 0, 3, 6, 9 and 30 days with at least three libraries each. Group by genotype, age and replicate. A fixed random forest is tested over three rotations. Check genotype, tissue composition and depth before interpreting performance.
- **EarlyBird** uses [adult worm data, GSE208154](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE208154). Use days 1, 3, 5, 8 and 11. Day 15 lacks a second series. Train a fixed forest within one time course, score every cell of the other and reverse. Internal cell scores are discarded. Two courses give limited evidence for transfer.
- **HickoryDickory** uses [Tabula Muris Senis](https://doi.org/10.1038/s41586-020-2496-1) FACS myeloid and non-myeloid brain counts from `.raw`. Retain `mouse.id` as `mouse`, parse `age` in months and concatenate the two files across genes. Hold out whole mice across four folds. The MLP uses normalized inputs. Check for tissue and sex differences at each age.
- **PeterPan** uses [naked mole-rat epidermis, GSE152886](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152886). A fixed forest sees one training animal per age group in each fold, with another for validation and another for testing. With six animals, interpret performance as exploratory.

For the last four pilots put `tms_brain.h5ad` and `davie2018_brain.h5ad` in one data folder. Their required fields are `age` plus `mouse` and `library` respectively. Download `GSE152886_raw_data.csv.gz` and `GSE208154_RAW.tar` from GEO into the same folder. The converter checks their byte digests and writes `peterpan.h5ad` and `earlybird.h5ad`. It leaves the originals alone.

```bash
python examples/prepare_public.py data
python examples/clock_collection.py data --output results/collection
```

The comparison table is saved after each clock. Keep the fold and unit CSVs, file digests, per-run settings and predictions alongside it.

## Reanalyse the publication

Open `examples/timeflies-paper.ipynb` after installing the optional packages and Jupyter. Its default mode reads completed results or previews the plan. To fit from scratch set `CLOCKSMITH_ATLAS` and `CLOCKSMITH_ADFCA` to the head and disease datasets, `CLOCKSMITH_OUT` to a fresh folder and `CLOCKSMITH_TRAIN=1`. The reference uses five seeds, the model comparisons use seed 42 by default, and `CLOCKSMITH_REPEAT=1` repeats the comparison queue. Allow substantial RAM and disk space for the dense corrected layer. SHAP comparisons use 64 background and 64 evaluated cells per model.

The notebook reconstructs selected computational panels from Figures 1–4 and 6. It labels train and test sex separately. Check mapping, annotation, ambient RNA and library provenance before interpreting cross-sex results. Preserve literal symbols such as [nan](https://flybase.org/reports/FBgn0036414) during CSV import.

Within each tested neuron type, age, sex and genotype, the disease data provide one sample per arm. The sample analysis therefore reports effects without p-values. The separate historical cell-level screen is descriptive. Thousands of nuclei from one sample cannot supply biological replicates. The R enrichment and the Figure 5 lifespan experiment are outside this reanalysis.

## Grouped study experiments

The [study workflow](studies.md) can answer a different question on the same animals. Is a simple linear model using one summed count vector per subject competitive with fitting a neural network to individual cells?

```bash
python examples/grouped_pilots.py data --output results/paired-pilots
clocksmith catalog --html results/paired-pilots
```

Use the same mouse and naked mole-rat files as the collection. The script reuses the sample partitions from `clock_collection.py`. After summing raw counts per animal, it scales each profile to 10,000 and takes log1p. Ridge, Elastic Net and their equal mixture compete on validation subjects. Only the selected recipe is scored on each test group.

Keep the original sample rotations for paired comparisons. Use the same animals and units for the model and baselines. Compare against training-median age for regression or the majority class for classification. With small samples, report the individual errors and how they change across plausible partitions. Reserve another cohort for independent testing.

Add `--atlas atlas.h5ad --device cuda` for the two fly workflow checks. Each samples 64 nuclei per eligible library with seed 42, retains the six original library rotations, selects 512 variable genes inside each training set, and compares ridge, an MLP and a small CNN with a three-epoch neural training budget. These short runs check the grouped pipeline. Use `timeflies_libraries.py` for the full benchmark above.
