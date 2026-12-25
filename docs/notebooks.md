# Notebooks

The seven notebooks cover different points in a study. Start with the first to see a complete experiment on a small simulated dataset. The data review and the TimeFlies analysis are independent of that exercise.

## Open a notebook

With the [notebook dependencies](installation.md#optional-notebooks) installed, run the following command in your Clocksmith environment.

```bash
clocksmith launch
```

JupyterLab opens the quick start. Select another notebook from `examples` in the file browser. Use **Shift + Enter** to run one cell at a time. Each notebook explains the input it expects before fitting a model.

## Learn with simulated data

| Notebook | What you will do |
|---|---|
| `quickstart.ipynb` | Build a [ridge clock](quickstart.md) and check predictions for animals held out of training. |
| `build-a-clock.ipynb` | Estimate numeric ages with one cohort, then [compare age classifiers](guide/studies.md) and try a second cohort. |
| `compare-clocks.ipynb` | Score two clocks on the same animals and check whether [SHAP rankings](guide/evaluation.md) survive a change of seed. |
| `transfer.ipynb` | Save a clock, check input compatibility and [test an independent cohort](guide/transfer.md). |
| `validate-a-clock.ipynb` | Compare saved cell features with RNA baselines, inspect missing controls, put [intervals on predictions](guide/transfer.md) and [check gene trends in another cohort](guide/replication.md). |

## Work with experimental data

- **`check-data.ipynb`** opens a file picker for `.h5ad` inputs. Confirm the count layer, age units and sample identifiers. Read the [data checks](guide/checks.md) before deciding whether to filter cells. The review does not fit a clock.
- **`timeflies-paper.ipynb`** previews the [TimeFlies study](timeflies.md) or reads existing runs. Training needs the source atlases, optional dependencies and an explicit training switch. Opening the notebook does not start a full-atlas experiment.

## Keep runs separate

The default workspace is `~/Clocksmith` on each computer. To create a separate workspace, run `clocksmith launch --workspace my-study`. Existing files are preserved on subsequent launches. Use a fresh workspace when you want the examples from a newer package version.

Keep input files, configuration, split assignments and [results](guide/results.md) together for each study. Save edits and choose **File → Shut Down** to stop the local server and kernels.
