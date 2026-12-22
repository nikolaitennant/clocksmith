# Installation

Use 64-bit Python 3.11.5–3.13 on macOS, Windows or Linux. Python 3.12 is a good starting point.

Download the development version from [GitHub](https://github.com/nikolaitennant/clocksmith). With Git installed, run the following commands.

```bash
git clone https://github.com/nikolaitennant/clocksmith.git
cd clocksmith
```

You can also download the [source ZIP](https://github.com/nikolaitennant/clocksmith/archive/refs/heads/main.zip), extract it and open a terminal in the extracted folder. For the original TensorFlow study, follow the [TimeFlies instructions](https://github.com/rsinghlab/TimeFlies#installation).

## Create an environment

Open a terminal in the checkout or in the folder containing the wheel (`.whl`).

Create a virtual environment in a permanent location. Keep this environment for as long as you use the shortcut.

```bash
python -m venv .venv
```

On macOS or Linux, use `python3` if needed and activate with `source .venv/bin/activate`. In Windows PowerShell, use `py -3.12 -m venv .venv` if needed and activate with `.\.venv\Scripts\Activate.ps1`. If your workplace restricts script activation, use `.\.venv\Scripts\python.exe` for `python` and `.\.venv\Scripts\clocksmith.exe` for `clocksmith`. For NVIDIA on Windows, see the GPU instructions below before installing Clocksmith.

## Install Clocksmith

In the checkout, install the Python library and command line together.

```bash
python -m pip install .
python -m pip check
clocksmith --version
```

If you have a wheel, replace the first command with `python -m pip install "./clocksmith-1.0.0-py3-none-any.whl"` using the actual filename. Run `clocksmith catalog` to list models and recipes. The [Python quickstart](quickstart.md) runs in this environment.

## Optional notebooks

If you use Jupyter already, open `examples/quickstart.ipynb` from your checkout with a kernel that has Clocksmith installed. The data check uses ipywidgets and the gene comparison uses SHAP. For a self-contained setup including both dependencies, install the lab extra from your checkout.

```bash
python -m pip install ".[lab]"
clocksmith launch
```

For a wheel, use `python -m pip install "./clocksmith-1.0.0-py3-none-any.whl[lab]"` with the actual filename and run `clocksmith launch`.

JupyterLab opens `examples/quickstart.ipynb` directly. Choose **Run → Run All Cells** to fit a clock on simulated animals and plot its predictions. The first launch can take a minute. Nothing trains when you open the notebook.

By default the project lives in `~/Clocksmith`. Existing files stay intact. In the JupyterLab file browser you can find the following folders.

- `examples` contains seven notebooks, helper scripts and study plans. Start with `quickstart.ipynb`. Use `build-a-clock.ipynb` for a full study, `compare-clocks.ipynb` to compare models and genes, and `transfer.ipynb` to validate a frozen clock. Try `validate-a-clock.ipynb` to check how it handles new samples and estimate uncertainty. The TimeFlies notebook previews a plan. A full run requires the source data and additional dependencies.
- `data` is for your own files. Add a copy of an `.h5ad` file, open `examples/check-data.ipynb` and run all cells. Select **Inspect columns**, confirm the age, sample ID, count source and units, then choose **Check data**. Large matrices must fit in memory.
- `results` contains saved reports, including `quickstart/index.html` and `check-…/review.html`. Read the review before fitting a model to your own data.
- `docs/guide` contains the study and model guides.

Choose **File → Save Notebook** to keep edits. Use **File → Shut Down** in JupyterLab to stop the server and its kernels. Closing the tab alone can leave them running. Jupyter notebooks execute code with your account’s permissions. Use a dedicated folder, run only trusted notebooks and keep server URLs containing login tokens private.

## Optional desktop shortcut

Run this once from the environment you want the shortcut to use.

```bash
clocksmith launch --install-shortcut
```

| Platform | Where to find Clocksmith |
|---|---|
| macOS | Finder → Go → Home → Applications → Clocksmith.app |
| Windows | Start → All apps → Clocksmith |
| Linux | Applications menu → Clocksmith on desktops supporting .desktop files |

Use `--workspace "My study"` with either launch command to select a different project. The shortcut remembers the absolute path. If you move the Python environment, move the old shortcut aside and recreate it. Removing a shortcut leaves the project folder intact. There is no login or startup service.

Launch again to reopen the same project. If your browser does not appear, run `clocksmith launch --no-browser` in the environment and follow the local link Jupyter prints. For updated starter notebooks after an upgrade, choose a new workspace so edited copies stay intact.

## Test the distribution

To reproduce the installation test in a clean checkout, use `uv build --wheel` and `uv run --no-project --python 3.12 tests/wheel_check.py`. Keep just one wheel in `dist/`. The test makes an isolated environment outside the checkout, installs the base wheel, trains a tiny gated model and compares predictions after packaging and loading it, then tests a donor-level aggregation. It then installs the lab extra, creates a temporary shortcut, checks authentication and the configured kernel, and exercises the data check on a synthetic file. It checks each available default backend against itself. For reproducible inference across computers, select the same backend explicitly with `device="cpu"` and record library versions.

## Optional extras

| Extra | Adds | Needed for |
|---|---|---|
| `xgboost` | XGBoost | `model.name: xgboost` |
| `shap` | SHAP | `clocksmith explain`, `evaluation.shap` |
| `tune` | Optuna | `clocksmith tune` |
| `batch-correction` | scvi-tools | `clocksmith batch-correct` |
| `all` | All model and analysis extras above | Full analysis environment |
| `lab` | JupyterLab, notebook controls and SHAP | `clocksmith launch` |

```bash
python -m pip install -e ".[xgboost,shap,tune]"
```

The `batch-correction` extra keeps PyTorch below 2.16, because scvi-tools
does not yet import with newer releases. If that conflicts with the rest of
your environment, give batch correction an environment of its own: its
output is a pair of `.h5ad` files that any other environment can train on.

## GPUs

Training uses the first of these that it finds, then falls back to the CPU.
Set `device` in the config to force one.

| GPU | `device` | What to install |
|---|---|---|
| NVIDIA | `cuda` | Linux: nothing extra. Windows: the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/), installed before clocksmith |
| AMD | `cuda` | Linux only: the ROCm build of PyTorch from pytorch.org. PyTorch presents AMD GPUs as `cuda` |
| Intel | `xpu` | The XPU build of PyTorch from pytorch.org |
| Apple silicon | `mps` | Nothing; it is used automatically |

To see what PyTorch can use:

```bash
python -c "import clocksmith.utils.device as d; print(d.resolve_device())"
```

## Platform notes

macOS and XGBoost
: XGBoost needs OpenMP: `brew install libomp`. PyTorch and XGBoost each bring
  their own OpenMP runtime and cannot share a Python process on macOS, so
  clocksmith loads each only when a model needs it. From the command line this
  is invisible, and `clocksmith compare` runs every variant in its own process
  for the same reason. In a notebook, train neural and XGBoost models in
  separate kernels.

Windows
: No extra steps. Paths in config files may use forward slashes.

## Checking the install

```bash
clocksmith --version
clocksmith init          # writes clocksmith.yaml, the full set of options
```

## For development

```bash
uv sync
uv run pytest
```

See `CONTRIBUTING.md` in your checkout for the lint, type and documentation checks.
