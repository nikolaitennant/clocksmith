<h1 align="center">
  <img src="docs/_static/clocksmith-wordmark.svg" width="420" alt="clocksmith">
</h1>

[![PyPI](https://img.shields.io/pypi/v/clocksmith.svg)](https://pypi.org/project/clocksmith/)
[![CI](https://github.com/nikolaitennant/clocksmith/actions/workflows/ci.yml/badge.svg)](https://github.com/nikolaitennant/clocksmith/actions/workflows/ci.yml)
[![Paper](https://img.shields.io/badge/Sci.%20Rep.-10.1038%2Fs41598--026--48613--0-blue)](https://doi.org/10.1038/s41598-026-48613-0)
[![Python](https://img.shields.io/badge/python-3.11.5%2B-blue)](pyproject.toml)

Clocksmith is a Python toolkit for building, interpreting and testing aging clocks from single-cell and single-nucleus RNA sequencing data.

**Can a clock predict the age of an animal it has never seen?** One mouse can contribute thousands of cells. If cells from the same mouse appear in both training and testing, the clock may recognize the mouse. Clocksmith keeps each animal or donor together when you split by sample. You can then check which genes influenced the predictions and test the clock in a second study.

Clocksmith grew out of [TimeFlies](docs/timeflies.md), our work on aging in the fruit fly head. The [original study](https://doi.org/10.1038/s41598-026-48613-0) used TensorFlow. Clocksmith includes a PyTorch implementation of that model alongside simpler baselines.

[Documentation](https://nikolaitennant.com/clocksmith/) · [Installation](docs/installation.md) · [Notebooks](docs/notebooks.md) · [Python API](docs/reference/api.md) · [Command line](docs/reference/cli.md)

## Quickstart

Use Python 3.12 in a [virtual environment](docs/installation.md#create-an-environment). The example needs only a CPU. It includes 432 simulated cells from 18 animals.

```bash
python -m pip install clocksmith
```

```python
import clocksmith as cs

cells = cs.datasets.synthetic()
study = cs.prepare(cells, age="age", sample="animal", units="months", layer="X")
plan = cs.plan(
    study.bulk(), models=["ridge"], task="regression",
    folds=3, device="cpu", output="results/quickstart",
)
result = cs.run_plan(plan)
print(result.predictions["animal"].nunique())  # 18
print(result.scores()["unit_mae"])  # Mean absolute error in months
```

Open `results/quickstart/index.html`. Each animal has one prediction from a model trained without its cells. Under **Simple controls**, compare the clock with `depth`. Older animals in this simulation tend to have more RNA counts, so depth alone gives a useful prediction. The [walkthrough](docs/quickstart.md) explains how to read the comparison and use your own data.

Prefer a notebook? Install `python -m pip install "clocksmith[lab]"`, run `clocksmith launch` and select **Run → Run All Cells** in the [quickstart](examples/quickstart.ipynb).

## Build a clock

| Question | Where to start |
|---|---|
| Can I use my own data? | [Check the input](examples/check-data.ipynb) for duplicate profiles, uncertain sample IDs, missing controls and batch effects. Review any [filtering decisions](docs/guide/checks.md) before training. |
| Which model should I use? | [Build a clock](examples/build-a-clock.ipynb) with a simple baseline. Compare [eleven built-in models](docs/guide/models.md) or your own estimator on the same held-out samples. |
| Which genes matter? | [Compare clocks](examples/compare-clocks.ipynb) across training seeds. Match the [top genes](docs/guide/evaluation.md#compare-clock-genes-with-expression-changes) to increases and decreases in expression. |
| Do the gene trends repeat? | [Choose genes in one study](docs/guide/replication.md) and check their age trends in another. Explore how the answer changes when you leave one sample out. |
| Will it work in another experiment? | [Freeze a clock](examples/transfer.ipynb), check compatibility and score new animals. [Inspect uncertainty](examples/validate-a-clock.ipynb) and see which controls a calibration missed. |

For repeatable experiments, edit [study.yaml](examples/study.yaml), preview the fits with `clocksmith study study.yaml --dry-run` and [review the study](docs/guide/studies.md) before training. You can also [queue and resume individual fits](docs/guide/experiments.md).

A gene can help a clock predict age without causing the changes that come with age. The [interpretation guide](docs/guide/evaluation.md) explains how to check which signals recur across fits.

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

## Citing

Cite [Clocksmith](CITATION.cff) with the version you used. For example, in a Python session run `import clocksmith as cs` and check `cs.__version__`. For work based on TimeFlies, also cite the original paper.

> Tennant, Pavuluri, Singh, Cortez, O'Connor-Giles, Larschan & Singh.
> *An snRNA-seq aging clock for the fruit fly head sheds light on sex-biased aging.*
> Scientific Reports (2026). [doi:10.1038/s41598-026-48613-0](https://doi.org/10.1038/s41598-026-48613-0)

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md) and
[AUTHORS.md](AUTHORS.md).

The code uses the [BSD 3-Clause License](LICENSE). Keep the copyright notice and avoid implying endorsement. Datasets and any future weight releases have separate terms.
