<h1 align="center">
  <img src="docs/_static/clocksmith-wordmark.svg" width="420" alt="clocksmith">
</h1>

[![PyPI](https://img.shields.io/pypi/v/clocksmith.svg)](https://pypi.org/project/clocksmith/)
[![CI](https://github.com/nikolaitennant/clocksmith/actions/workflows/ci.yml/badge.svg)](https://github.com/nikolaitennant/clocksmith/actions/workflows/ci.yml)
[![Paper](https://img.shields.io/badge/Sci.%20Rep.-10.1038%2Fs41598--026--48613--0-blue)](https://doi.org/10.1038/s41598-026-48613-0)
[![Python](https://img.shields.io/badge/python-3.11.5%2B-blue)](pyproject.toml)

Clocksmith is a Python toolkit for building, interpreting and testing aging clocks from single-cell and single-nucleus RNA sequencing data.

**Can a clock predict the age of a mouse it has never seen?** One mouse can contribute thousands of cells. If some go into training and others into testing, the model has already seen that mouse. Clocksmith can keep each animal's cells together and show how well the clock does on new animals.

Give it RNA counts, ages and sample IDs. You get a report with predictions, comparisons against simple controls and a record of which samples went into each fit. You can also check whether the genes the clock uses show similar age trends in another study.

[Documentation](https://nikolaitennant.com/clocksmith/) · [Installation](https://nikolaitennant.com/clocksmith/installation.html) · [Your own data](#use-your-own-data) · [Notebooks](https://nikolaitennant.com/clocksmith/notebooks.html) · [Python API](https://nikolaitennant.com/clocksmith/reference/api.html) · [Command line](https://nikolaitennant.com/clocksmith/reference/cli.html)

## Quickstart

Start in a [Python 3.12 virtual environment](https://nikolaitennant.com/clocksmith/installation.html#create-an-environment). The demo runs on a CPU and generates 432 simulated cells from 18 animals.

```bash
python -m pip install clocksmith
clocksmith demo
```

Each animal gets one prediction from a model trained without its cells. Here is an example run.

```text
Mean absolute error per animal in months (lower is better)
  Ridge clock          3.29
  Sequencing depth     2.39
  Training median      7.00
  Training mean        7.33
```

The ridge clock beat guessing the median age, but **total RNA counts alone did better**. Older animals have higher counts in this simulation. That's why Clocksmith flags sequencing depth. Try this check on your own data before interpreting individual genes.

Open **`results/demo/index.html`** to explore the results. In the same folder, `predictions.csv` has one row per animal and `splits.csv` shows which animals were held out in each fold. The [walkthrough](https://nikolaitennant.com/clocksmith/quickstart.html) explains the controls.

## Run the same study in Python

`study.bulk()` sums the counts for each animal. Each of the three folds holds out a different set of animals for testing.

```python
import clocksmith as cs

cells = cs.datasets.synthetic()
study = cs.prepare(cells, age="age", sample="animal", units="months", layer="X")
result = study.bulk().benchmark(
    models=["ridge"], task="regression", folds=3,
    device="cpu", output="results/quickstart",
)
print(result.predictions.head())
print(round(result.scores()["unit_mae"], 2))  # 3.29 months in the example
```

To let Clocksmith choose a [model](https://nikolaitennant.com/clocksmith/guide/models.html), try `models=["ridge", "elastic_net"]` in a new output folder. Each fold uses validation animals to choose between the two models and their average.

To see how much the model or preprocessing changes the answer, use [`cs.compare_recipes`](docs/guide/studies.md#compare-fixed-models). It tests every combination on the same held-out animals.
Then [compare the genes each model used](docs/guide/studies.md#do-the-same-genes-keep-coming-up) with `comparison.explain()`.

Prefer a notebook? Run `python -m pip install "clocksmith[lab]"` followed by `clocksmith launch`. Select **Run → Run All Cells** in the [quickstart](examples/quickstart.ipynb).

## Use your own data

Run `clocksmith inspect my_cells.h5ad` to see the available matrices and labels. This example uses an AnnData file with one row per cell, one column per gene and raw counts in `.layers["counts"]`. Here's a sample of `.obs`, with age in years.

| Cell ID | donor_id | donor_age |
|---|---|---:|
| D01:L1:AAAC-1 | D01 | 42 |
| D01:L2:AAAC-1 | D01 | 42 |
| D02:L1:ATTC-1 | D02 | 67 |

Here the same barcode occurs in two libraries. Include the library in the cell ID and keep `donor_id` as the grouping column.

```python
import clocksmith as cs

study = cs.prepare(
    "my_cells.h5ad", age="donor_age", sample="donor_id",
    units="years", layer="counts",
)
study.report("results/review")
```

Use `layer="X"` if the raw counts are in `.X`. Open `results/review/review.html` and check the donor count against your records. If you have multiple libraries per donor, use the donor ID to keep them together.

With enough independent donors, fit a baseline. Regression works even when every donor has a different age.

```python
baseline = study.bulk().benchmark(
    models=["ridge"], task="regression", folds=3,
    device="cpu", output="results/donor-ridge",
)
print(baseline.scores()["unit_mae"])  # Mean absolute error in years per donor
```

See the [input guide](https://nikolaitennant.com/clocksmith/guide/your-data.html) for paired CSV files or [10x and Matrix Market](https://nikolaitennant.com/clocksmith/guide/studies.html#counts-and-labels) for sparse counts.

## Build a clock

| Research task | Start here |
|---|---|
| Use your own AnnData or `.h5ad` file | [Check labels, duplicates and batch effects](examples/check-data.ipynb), then [compare ages across sites](https://nikolaitennant.com/clocksmith/guide/checks.html#do-the-sites-cover-comparable-ages) |
| Build a clock | [Fit a baseline](examples/build-a-clock.ipynb), then try [your own estimator](https://nikolaitennant.com/clocksmith/guide/studies.html#change-the-model) |
| Choose genes for follow-up | [Compare rankings across fits](examples/compare-clocks.ipynb) and [check the trends in a second study](https://nikolaitennant.com/clocksmith/guide/replication.html) |
| Test a trained clock elsewhere | [Freeze the model](examples/transfer.ipynb) and [evaluate predictions on a new cohort](examples/validate-a-clock.ipynb) |
| Repeat the analysis | [Save the study design](examples/study.yaml), [inspect the splits](https://nikolaitennant.com/clocksmith/guide/studies.html) and [resume a queue](https://nikolaitennant.com/clocksmith/guide/experiments.html) |

A gene can help predict age without causing age-related changes. See [what the TimeFlies lifespan experiment tested](https://nikolaitennant.com/clocksmith/purpose.html#an-example-from-timeflies).

## Six clock recipes across four species

Clocksmith grew out of [TimeFlies](https://nikolaitennant.com/clocksmith/timeflies.html), our research on aging in fruit flies. It includes a PyTorch implementation of the fly clock and a common workflow for training other clocks.

| Recipe | Tissue and task | Held-out unit |
|---|---|---|
| [TimeFlies](examples/timeflies_libraries.py) | Fly head, four age groups | Sequencing library |
| [LateBloomer](examples/timeflies_libraries.py) | Fly head, three older age groups | Sequencing library |
| [BrainWave](examples/clock_collection.py) | Fly brain, five age groups | Sequencing library |
| [EarlyBird](examples/clock_collection.py) | Worm, five age groups | Time course |
| [HickoryDickory](examples/clock_collection.py) | Mouse brain, age in months | Mouse |
| [PeterPan](examples/clock_collection.py) | Naked mole-rat skin, young or aged | Animal |

These are [training recipes](https://nikolaitennant.com/clocksmith/guide/collection.html). Bring the source data to fit each model. The two fly-head recipes share data. No fitted weights are included.

The [TimeFlies notebook](examples/timeflies-paper.ipynb) distinguishes the cell-level split used for comparison with the paper from the library-level test above. The [original TensorFlow repository](https://github.com/rsinghlab/TimeFlies#research-revisions) documents the research revisions.

## Citing

Cite [Clocksmith](CITATION.cff) with the version you used. For example, in a Python session run `import clocksmith as cs` and check `cs.__version__`. For work based on TimeFlies, also cite the original paper.

> Tennant, Pavuluri, Singh, Cortez, O'Connor-Giles, Larschan & Singh.
> *An snRNA-seq aging clock for the fruit fly head sheds light on sex-biased aging.*
> Scientific Reports (2026). [doi:10.1038/s41598-026-48613-0](https://doi.org/10.1038/s41598-026-48613-0)

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md) and
[AUTHORS.md](AUTHORS.md).

The code uses the [BSD 3-Clause License](LICENSE). Keep the copyright notice and avoid implying endorsement. Datasets and any future weight releases have separate terms.
