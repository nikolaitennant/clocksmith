# Contributing

## Where the code lives

The Python package lives in [src/clocksmith](src/clocksmith/). Start with
[`__init__.py`](src/clocksmith/__init__.py) to find the implementation of a
public function, or [`cli/parser.py`](src/clocksmith/cli/parser.py) for a command.

Group code by the operation a researcher is trying to perform. A single
module is enough for shared configuration, exceptions or a small dataset.
Use a package when an operation has several parts that can change separately.
For example, fitting a correction needs scVI, while applying its saved
transform only needs the numerical arrays.

| If you want to change… | Start here, relative to `src/clocksmith/` |
| --- | --- |
| How counts are checked and turned into model inputs | `data/checks.py`, `data/quality.py`, `data/prepare.py` |
| Which genes the model sees during training | `data/genes.py` |
| How scVI is fitted and reused | `batch_correction/fit.py`, `batch_correction/frozen.py` |
| What happens when you run a command | `cli/studies.py` for grouped studies and the demo, `cli/runs.py` for individual runs |
| Training, evaluation and prediction | `pipeline/training.py` for fitting, `pipeline/scoring.py` for applying a fitted model |
| Finding and loading a saved run | `pipeline/runs.py`, `config.py`, `results.py` |
| An estimator or network | `models/base.py` for the interface, `models/classical.py`, `models/networks.py` or `models/extensions.py` for implementations |
| How samples stay together during model selection | `studies/folds.py`, `studies/tuning.py`, `studies/engine.py` |
| Comparing fixed architectures and preprocessing on the same samples | `studies/recipes.py`, `studies/report/recipes.py` |
| Comparing SHAP rankings across fitted recipes | `studies/explanations.py`, `genes/rankings.py` |
| Sharing a fitted clock | `clocks/archive.py` for one run, `clocks/pretrained.py` for a study or ensemble |
| Whether a cohort matches a saved clock | `studies/transfer/query.py` for sample identity, pooling and gene coverage |
| Predictions and paired comparisons | `studies/transfer/clock.py`, `studies/transfer/predictions.py`, `studies/transfer/comparison.py` |
| Computing scores and reporting results | `studies/combine.py` for scores, `studies/report/` for the cohort, benchmark, transfer and gene reports |
| How gene rankings are explained and compared | `interpret.py`, `genes/rankings.py`, `studies/replication.py` |
| Comparing expression or checking an assay | `genes/expression.py`, `genes/contrasts.py`, `genes/coverage.py` |

To trace the ridge clock in the [transfer notebook](examples/transfer.ipynb),
start with `prepare` and `Study.bulk` in `studies/study.py`. The call to
`benchmark` creates a plan in `studies/plan.py` and runs it in
`studies/engine.py`. The notebook saves and reloads the clock through
`clocks/pretrained.py` before calling `Clock.validate` in `studies/transfer/clock.py`.
See [the external validation tests](tests/test_external_validation.py) for
examples of inputs that should fail.

Use [tests/unit](tests/unit/) for individual components and [tests](tests/)
for workflows. Keep runnable examples in [examples](examples/) and the
user guide in [docs/guide](docs/guide/).

## Setting up

clocksmith uses [uv](https://docs.astral.sh/uv/) for environments.

```bash
git clone https://github.com/nikolaitennant/clocksmith
cd clocksmith
uv sync                 # creates .venv with the package and the dev tools
uv run pre-commit install
```

On macOS, XGBoost also needs `brew install libomp`.

For launcher work, run `uv sync --extra lab` and `uv run --extra lab clocksmith launch --workspace "outputs/dev project"`. The wheel check installs both the core and optional workspace in a separate temporary environment. It creates a temporary shortcut and shuts down its own test server.

## Checks

The same three commands run in CI:

```bash
uv run pytest           # tests; warnings are errors
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

The documentation in `docs/` is built with Sphinx, and CI fails on any
warning:

```bash
uv sync --locked --python 3.13 --no-dev --group docs
uv run --python 3.13 --no-sync sphinx-build -W -b html docs docs/_build/html
```

### Publishing the manual

The [public manual](https://nikolaitennant.com/clocksmith/) uses GitHub Pages.
Build into a fresh folder with `uv run --python 3.13 --no-sync python docs/build_pages.py outputs/pages-review`.
Review the generated pages, API text, search index and file list before publishing.
Keep study results, weights, source modules and local paths out of that directory.
The build checks file types and common private paths. It cannot judge research sensitivity.

Publish only the reviewed contents, including `.nojekyll`, to the separate
`gh-pages` branch. Use a fresh checkout of that branch, review the diff
and push a normal commit. Never merge the source branch into it.
Check the live quick start, search and TimeFlies page after deployment.

The tests generate their own small dataset, so none of them need real data.
They train each model for a few seconds and check that it recovers a signal
planted in that dataset, which is how a change that breaks learning gets
caught rather than one that merely breaks the code.

## Conventions

- Docstrings follow the [numpydoc](https://numpydoc.readthedocs.io/) style.
- Errors caused by a user's config or data raise a `ClocksmithError` subclass
  with a message that says what to do next. The command line prints those
  without a traceback; anything else is treated as a bug.
- PyTorch and XGBoost are imported only inside the functions that need them.
  On macOS the two cannot share a process (see `utils/openmp.py`), and
  `import clocksmith` should stay fast.
- Anything fitted to data (gene selection, scaling, class order) belongs in
  `Preprocessor` and must be fitted on training cells only.
- Add a line to `CHANGELOG.md` under *Unreleased* for any change a user
  would notice.

## Releasing

1. Update the version in `CITATION.cff` and move the changes in `CHANGELOG.md` under that version. Run the full CI workflow on the release commit.
2. Tag the tested commit `vX.Y.Z`. Build from a clean checkout of the tag with `uv build`. Check the metadata with `uvx twine check --strict dist/*` and exercise the wheel with `uv run --no-project --python 3.12 tests/wheel_check.py`.
3. Inspect both archives. In `dist`, run `shasum -a 256 *.whl *.tar.gz > SHA256SUMS`. Attach the wheel, source distribution and checksums to the GitHub release for this tag. Verify the downloads. The manual has its own publication steps above.
4. To also publish on PyPI, configure a [trusted publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) for `nikolaitennant/clocksmith`, workflow `release.yml` and environment `pypi`. Run `gh workflow run release.yml --ref vX.Y.Z` on the published tag. It checks the release files and uploads those same distributions. Verify the new version in a clean environment.

## Licensing of contributions

Contributions are accepted under the same [BSD 3-Clause License](LICENSE) as
the rest of the package. Opening a pull request is taken as agreeing to that;
you keep the copyright in what you wrote.
