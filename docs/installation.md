# Installation

Use 64-bit Python 3.11.5–3.13 on macOS, Windows or Linux. Python 3.12 is a good starting point.

The [PyPI package](https://pypi.org/project/clocksmith/) includes the seven starter notebooks. The first example runs on a CPU with simulated data. For the original TensorFlow study, follow the [TimeFlies instructions](https://github.com/rsinghlab/TimeFlies#installation).

## Create an environment

Open a terminal in a folder where you can keep the environment. If you create a desktop shortcut later, it will use that folder.

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If Windows restricts script activation, use `.\.venv\Scripts\python.exe` for `python` and `.\.venv\Scripts\clocksmith.exe` for `clocksmith`. For NVIDIA on Windows, follow the [GPU instructions](#gpus) before installing Clocksmith.

## Install Clocksmith

Start with the base package in your activated environment.

```bash
python -m pip install clocksmith
clocksmith demo
```

Open `results/demo/index.html` to compare predictions for 18 simulated animals. Run `clocksmith catalog` to list the models and recipes or follow the [Python quickstart](quickstart.md).

## Optional notebooks

```bash
python -m pip install "clocksmith[lab]"
clocksmith launch
```

The `lab` extra includes JupyterLab, ipywidgets for the data check and SHAP for gene comparisons. If you already use Jupyter, install the extra in your notebook kernel's environment.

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
python -m pip install "clocksmith[xgboost,shap,tune]" "shap>=0.50"
```

The XGBoost extra installs version 3.2 or later. In our checks, XGBoost
3.0.5 and 3.1.0 could train a model but failed to save it with scikit-learn
1.8.0 and 1.9.1. If you are reproducing an older study, keep the original
environment and model files intact.

To explain XGBoost models, use SHAP 0.50 or later in a NumPy 2 environment.
Earlier SHAP releases can fail to read the starting scores for multiple
classes. Training and prediction alone do not require SHAP.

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
| Apple silicon | `mps` | PyTorch uses MPS automatically when available |

Check which device Clocksmith will use.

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
python -m pip check
clocksmith --version
clocksmith init          # writes clocksmith.yaml, the full set of options
```

## Install a specific release

For a reproducible study, pin a version with `python -m pip install "clocksmith==0.5.0"`. Include the notebooks with `python -m pip install "clocksmith[lab]==0.5.0"`. You can also download the wheel and checksums from [GitHub Releases](https://github.com/nikolaitennant/clocksmith/releases). In the download folder, run `python -m pip install ./clocksmith-0.5.0-py3-none-any.whl`.

## For development

To work on Clocksmith itself, clone the repository and install the development dependencies with [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/nikolaitennant/clocksmith.git
cd clocksmith
uv sync
uv run pytest
```

See `CONTRIBUTING.md` in your checkout for the lint, type and documentation checks.
