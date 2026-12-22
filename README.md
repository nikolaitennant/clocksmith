<h1 align="center">
  <img src="docs/_static/clocksmith-wordmark.svg" width="420" alt="clocksmith">
</h1>

[![CI](https://github.com/nikolaitennant/clocksmith/actions/workflows/ci.yml/badge.svg)](https://github.com/nikolaitennant/clocksmith/actions/workflows/ci.yml)
[![Paper](https://img.shields.io/badge/Sci.%20Rep.-10.1038%2Fs41598--026--48613--0-blue)](https://doi.org/10.1038/s41598-026-48613-0)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)

Clocksmith is a Python toolkit for building, interpreting and testing aging clocks from single-cell and single-nucleus RNA sequencing data. It works with AnnData objects and `.h5ad` files. Use it to check sample labels, fit a model, examine the genes behind its predictions and test it on unseen donors.

[Documentation](https://nikolaitennant.com/clocksmith/) · [Quickstart notebook](examples/quickstart.ipynb) · [Installation](docs/installation.md) · [Study design](docs/guide/studies.md) · [Python API](docs/reference/api.md) · [Models](docs/guide/models.md) · [Clock collection](docs/guide/collection.md)

For the fly-head study, start with the [TimeFlies model card](https://nikolaitennant.com/clocksmith/timeflies.html). It links the original TensorFlow project to the PyTorch recipe and explains how the test unit changes the interpretation of the result.

## Quickstart

Use Python 3.11–3.13 in a virtual environment. For activation steps and a ZIP download, see the [installation guide](https://nikolaitennant.com/clocksmith/installation.html).

```bash
git clone https://github.com/nikolaitennant/clocksmith.git
cd clocksmith
python -m pip install .
```

Can a clock predict the age of an animal whose cells it has never seen? This example uses 18 simulated animals. Summing the counts within each animal gives each one equal weight. Three test folds give each animal one held-out prediction.

```python
import clocksmith as cs

cells = cs.datasets.synthetic()
study = cs.prepare(cells, age="age", sample="animal", units="months", layer="X")
plan = cs.plan(
    study.bulk(), models=["ridge"], task="regression", folds=3,
    device="cpu", output="results/quickstart",
)
print(plan.preview())
result = cs.run_plan(plan)
print(result.predictions[["animal", "age", "predicted"]].head())
```

Open `results/quickstart/index.html` to inspect prediction errors. The simulation contains an age effect by design. No data download or GPU is required.

The [quickstart notebook](examples/quickstart.ipynb) plots the predictions. Use your existing Jupyter environment or [install the optional notebook tools](docs/installation.md#optional-notebooks) and run `clocksmith launch`. For real data, start with the [data checks](examples/check-data.ipynb).

## Build a clock

The [full study notebook](examples/build-a-clock.ipynb) follows a second synthetic cohort through training and transfer. With your own file, start by checking which column identifies an independent animal, donor or library. This example predicts age in months from one profile per mouse.

```python
import clocksmith as cs

study = cs.prepare("brain.h5ad", age="age", sample="mouse", units="months", layer="X")
study.report("results/review")
queue = cs.plan(
    study.bulk(), task="regression", models=["ridge", "elastic_net"],
    folds=4, ensemble=True, output="results/brain",
)
print(queue.preview())
result = cs.run_plan(queue)
print(result.leaderboard())   # Validation data
print(result.scores())        # Unseen mice
```

Open `results/brain/index.html` for per-mouse errors, uncertainty, simple controls, the weakest samples, a methods draft and an editable figure. The saved plan records each split and a fingerprint of the input. Rerunning it reuses completed fits.

For a cell-level age classifier pass `study` directly. Choose from [eleven built-in models](docs/guide/models.md), register a scikit-learn or PyTorch factory, or bring predictions from another tool. The CNN accepts `small`, `medium`, `large` and `timeflies` settings plus explicit block sizes.

```python
variants = {
    "baseline": {"model.name": "ridge"},
    "ordered": {"model.name": "ordinal"},
    "gated": {"model.name": "gated_mlp", "mlp.hidden_layers": [128, 64]},
    "compact": {"model.name": "cnn", **cs.cnn_settings("small")},
    "wide": {"model.name": "cnn", **cs.cnn_settings(filters=[32, 96], dense=[64])},
}
comparison = cs.benchmark(study, models=variants, folds=4, output="results/cells")
clock = comparison.best()
print(clock.check_compatibility("second-cohort.h5ad"))
```

The winning recipe can differ across test folds. The frozen clock pools saved fits of the validation leader. Check it on independent samples before using it for [matched intervention analysis](docs/guide/studies.md#compare-an-intervention). A clock can recognize study design, sequencing depth or cell composition. The reports include controls to help detect these shortcuts.

## Do the results hold up?

The [comparison notebook](examples/compare-clocks.ipynb) trains two networks on synthetic counts, tests them on the same six unseen animals and repeats one model with three seeds. Install the `shap` extra for the last section. It runs on CPU and needs no atlas.

- [Compare saved clocks](docs/guide/studies.md#compare-frozen-clocks) with `cs.compare_clocks`. See how many samples improve, which is hardest and whether a few large libraries dominate the average.
- [Check gene stability](docs/guide/evaluation.md#check-gene-stability) with `cs.explain_replicates` and `cs.ranking_stability`. Keep the same background and test cells across fits, then count how often each gene makes the top list.

## Run from a study file

Copy [study.yaml](examples/study.yaml) next to the input and edit the column names. The command line and notebook use the same implementation.

```bash
clocksmith inspect cells.h5ad
clocksmith study study.yaml --dry-run
clocksmith study study.yaml --review
clocksmith study study.yaml
clocksmith catalog --html results
```

Open `results/catalog.html` to browse your reports, the research recipes and model descriptions. For a smaller introduction to individual runs see [the original tutorial](examples/tutorial.ipynb).

## Check the data first

Here `age` is the target, `library` identifies a sample, and `dataset` is the source batch. Substitute columns from your own `.obs` table. Raw counts belong in `.X` or a named [counts layer](docs/guide/your-data.md).

```python
import clocksmith

report = clocksmith.check("cells.h5ad", sample="library", batch="dataset")
print(report)
```

Review warnings about non-unique IDs, repeated profiles, missing replication, count quality and age–batch confounding. A repeated count vector can be genuine. Clocksmith leaves it in place. If you decide to filter cells, [save an audit table](docs/guide/checks.md) with `qc_cells`.

## Reproduce a single fit

```python
run = clocksmith.train(
    "cells.h5ad", target="age", model="mlp",
    settings={"holdout.n_cells": 0.1}, skip_existing=True,
)
print(run.run_dir)
print(clocksmith.runs("cells.h5ad"))
```

This quick example tests random cells. For a claim about new samples, reserve **whole samples for both validation and testing**. For example, with libraries A–F, use A and B to fit, C and D to stop training, and E and F to test. Make sure training includes every target class. Give each split its own dataset name.

```python
strict = clocksmith.train(
    "cells.h5ad", dataset="by-library", target="age",
    settings={
        "holdout.group_by": "library",
        "holdout.test_groups": ["E", "F"],
        "holdout.validation_groups": ["C", "D"],
    },
)
```

Each dataset gets a folder in `results/` with `split.json`, `summary.csv` and a directory per run containing the model, preprocessing, configuration, scores and per-cell predictions. Choose models using validation scores. Reserve the test set for reporting.

## Queue a comparison

Copy [queue.yaml](examples/queue.yaml) next to your input file. Adjust the file name and preview the queue before training.

```bash
clocksmith check cells.h5ad --sample library --batch dataset --json checks.json
clocksmith queue queue.yaml --dry-run
clocksmith queue queue.yaml
clocksmith runs cells.h5ad
```

Rerun the same queue to resume after an interruption. Clocksmith validates variant settings up front, records each completed comparison and checks input identity before reuse. In Python use `clocksmith.queue(Path("queue.yaml"), dry_run=True)` with `Path` from `pathlib`.

## Test a clock on a second cohort

The [transfer notebook](examples/transfer.ipynb) compares three ways to turn each animal’s cells into one prediction. It then packages a separate ridge baseline and checks it on new animals. Use the [transfer guide](docs/guide/transfer.md) to freeze an ensemble, load a checksum-verified model or apply a saved scVI transform to new raw counts.

```python
raw = cs.prepare("brain.h5ad", age="age", sample="mouse", units="months",
                 layer="X", preprocessing="raw")
pool = cs.pooling_benchmark(raw, task="regression", folds=4,
                            seeds=[42, 11, 1], output="results/pooling")
print(pool.scores)  # pseudobulk, mean pooling and learned attention
```

Check performance in untreated samples before interpreting an intervention. If predictions fail to order control ages or only work in one sex, report that limitation. Keep the next independent test set untouched while investigating.

## Six clock recipes across four species

| Recipe | Tissue and task | Held-out unit |
|---|---|---|
| [TimeFlies](examples/timeflies_libraries.py) | Fly head, four age groups | Sequencing library |
| [LateBloomer](examples/timeflies_libraries.py) | Fly head, three older age groups | Sequencing library |
| [BrainWave](examples/clock_collection.py) | Fly brain, five age groups | Sequencing library |
| [EarlyBird](examples/clock_collection.py) | Worm, five age groups | Time course |
| [HickoryDickory](examples/clock_collection.py) | Mouse brain, age in months | Mouse |
| [PeterPan](examples/clock_collection.py) | Naked mole-rat skin, young or aged | Animal |

The [collection guide](docs/guide/collection.md) lists the source datasets and explains each evaluation design. The two fly-head recipes share data. These examples require training and do not include fitted weights.

The [TimeFlies notebook](examples/timeflies-paper.ipynb) separates the cell-level split used for comparison with the [published study](https://doi.org/10.1038/s41598-026-48613-0) from the library-level experiment above. The [original TensorFlow implementation](https://github.com/rsinghlab/TimeFlies#research-revisions) remains available. To compare cell and sample models on the same animals, see [grouped study experiments](docs/guide/collection.md#grouped-study-experiments).

## Documentation

See [installation](docs/installation.md), [your own data](docs/guide/your-data.md), [data checks](docs/guide/checks.md), [running experiments](docs/guide/experiments.md), [age comparisons](docs/guide/acceleration.md) and the [full guide](docs/index.md).

## Citing

Please cite the study when using Clocksmith or TimeFlies.

> Tennant, Pavuluri, Singh, Cortez, O'Connor-Giles, Larschan & Singh.
> *An snRNA-seq aging clock for the fruit fly head sheds light on sex-biased aging.*
> Scientific Reports (2026). [doi:10.1038/s41598-026-48613-0](https://doi.org/10.1038/s41598-026-48613-0)

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md) and
[AUTHORS.md](AUTHORS.md).

The code uses the [BSD 3-Clause License](LICENSE). Keep the copyright notice and avoid implying endorsement. Datasets and any future weight releases have separate terms.
