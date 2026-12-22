"""The names of the files clocksmith writes, and the scores it leads with.

Every name a run folder or a dataset folder uses lives here, so that a reader
can see the whole layout at once and so that two modules cannot drift apart
over what a file is called. The layout itself is described in
:mod:`clocksmith.pipeline` and in the results guide.

The names of the model files are deliberately elsewhere, in
:mod:`clocksmith.models.files`, so that reading one does not import this
module's neighbours; see that module for why.
"""

from __future__ import annotations

# In a run's folder.
CONFIG_FILE = "config.yaml"
RUN_FILE = "run.json"
PREPROCESSOR_FILE = "preprocessor.json"
HISTORY_FILE = "history.json"
METRICS_FILE = "metrics.json"
PREDICTIONS_FILE = "predictions.csv"
GROUP_METRICS_FILE = "metrics_by_group.csv"
DEPTH_BASELINE_FILE = "depth_baseline.joblib"
SHAP_FILE = "shap_values.npz"
IMPORTANCE_FILE = "gene_importance.csv"

# In a dataset's folder, beside the runs.
SUMMARY_FILE = "summary.csv"
SPLIT_FILE = "split.json"

# Inside a clock archive.
CHECKSUM_FILE = "archive.sha256"

# The scores worth printing first, per task. Everything else stays in
# metrics.json; these are what a person reads to see whether a run worked.
CLASSIFICATION_SCORES = ("accuracy", "f1", "auc")
REGRESSION_SCORES = ("mae", "rmse", "r2")


def headline_scores(task: str) -> tuple[str, ...]:
    """Return the score names to lead with for ``"classification"`` or ``"regression"``."""
    return CLASSIFICATION_SCORES if task == "classification" else REGRESSION_SCORES
