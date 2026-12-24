<h1 align="center">
  <img src="docs/_static/clocksmith-wordmark.svg" width="420" alt="clocksmith">
</h1>

[![PyPI](https://img.shields.io/pypi/v/clocksmith.svg)](https://pypi.org/project/clocksmith/)
[![CI](https://github.com/nikolaitennant/clocksmith/actions/workflows/ci.yml/badge.svg)](https://github.com/nikolaitennant/clocksmith/actions/workflows/ci.yml)
[![Paper](https://img.shields.io/badge/Sci.%20Rep.-10.1038%2Fs41598--026--48613--0-blue)](https://doi.org/10.1038/s41598-026-48613-0)
[![Python](https://img.shields.io/badge/python-3.11.5%2B-blue)](pyproject.toml)

Clocksmith is a Python toolkit for building, interpreting and testing aging clocks from single-cell and single-nucleus RNA sequencing data.

**Will a clock work on an animal it has never seen?** One mouse can contribute thousands of cells. Clocksmith lets you keep them together when you split the data, compare a model with simple controls and test whether the genes it uses show the same age trends in another study.

Clocksmith grew out of [TimeFlies](docs/timeflies.md), our research on aging in fruit flies. It includes a PyTorch implementation of the fly clock and a common workflow for testing other models on your own data.

[What can a clock tell us?](https://nikolaitennant.com/clocksmith/purpose.html) · [Installation](docs/installation.md) · [Notebooks](docs/notebooks.md) · [Python API](docs/reference/api.md) · [Command line](docs/reference/cli.md)

## Quickstart

Use Python 3.12 in a [virtual environment](docs/installation.md#create-an-environment). This example runs on a CPU with 432 simulated cells from 18 animals.

```bash
python -m pip install clocksmith
clocksmith demo
```

Open `results/demo/index.html`. Each animal gets one prediction from a model trained without its cells. Compare the clock's error in months with three simple alternatives. Two guess the median or mean age of the training animals. The third uses only the total RNA count. The [walkthrough](docs/quickstart.md) explains why that can work.

## Run the same study in Python

```python
import clocksmith as cs

cells = cs.datasets.synthetic()
study = cs.prepare(cells, age="age", sample="animal", units="months", layer="X")
result = study.bulk().benchmark(
    models=["ridge"], task="regression",
    folds=3, device="cpu", output="results/quickstart",
)
print(result.predictions["animal"].nunique())  # 18
print(result.scores()["unit_mae"])  # Mean absolute error in months
```

Ready to use your own counts? Start with `clocksmith inspect cells.h5ad` and [identify the age, count layer and donor columns](docs/guide/your-data.md). The simulation illustrates how to test a clock. Performance on real samples needs a separate evaluation.

Prefer a notebook? Run `python -m pip install "clocksmith[lab]"` followed by `clocksmith launch`. Select **Run → Run All Cells** in the [quickstart](examples/quickstart.ipynb).

## Build a clock

| Research task | Start here |
|---|---|
| Use your own AnnData or `.h5ad` file | [Check sample labels, duplicate profiles and batch effects](examples/check-data.ipynb) |
| Compare models on the same donors | [Fit a baseline](examples/build-a-clock.ipynb), then try [another model](docs/guide/models.md) or [your own estimator](docs/guide/studies.md#change-the-model) |
| Choose genes for follow-up | [Compare rankings across fits](examples/compare-clocks.ipynb) and [check the trends in a second study](docs/guide/replication.md) |
| Test a trained clock elsewhere | [Freeze the model](examples/transfer.ipynb) and [evaluate predictions on a new cohort](examples/validate-a-clock.ipynb) |
| Repeat the analysis | [Save the study design](examples/study.yaml), [inspect the splits](docs/guide/studies.md) and [resume a queue](docs/guide/experiments.md) |

A gene can help predict age without causing age-related changes. See [what the TimeFlies lifespan experiment tested](https://nikolaitennant.com/clocksmith/purpose.html#an-example-from-timeflies).

## Six clock recipes across four species

| Recipe | Tissue and task | Held-out unit |
|---|---|---|
| [TimeFlies](examples/timeflies_libraries.py) | Fly head, four age groups | Sequencing library |
| [LateBloomer](examples/timeflies_libraries.py) | Fly head, three older age groups | Sequencing library |
| [BrainWave](examples/clock_collection.py) | Fly brain, five age groups | Sequencing library |
| [EarlyBird](examples/clock_collection.py) | Worm, five age groups | Time course |
| [HickoryDickory](examples/clock_collection.py) | Mouse brain, age in months | Mouse |
| [PeterPan](examples/clock_collection.py) | Naked mole-rat skin, young or aged | Animal |

These are [training recipes](docs/guide/collection.md). Bring the source data to fit each model. The two fly-head recipes share data. No fitted weights are included.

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
