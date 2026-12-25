"""Sharing trained clocks.

A clock travels as one zip archive holding a trained run: its configuration,
fitted preprocessing, weights, scores and a model card. :func:`export_clock`
writes the archive; :func:`fetch_clock` takes a published clock's name, a URL
or a path, checks the archive and returns a run directory that every other
function accepts::

    run_dir = clocksmith.fetch_clock("timeflies")
    table = clocksmith.predict(run_dir, cells, missing_genes="zero")

Downloads are cached, by default in ``~/.cache/clocksmith``; set
``CLOCKSMITH_CACHE`` to put them elsewhere.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import shutil
import tempfile
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..batch_correction.frozen import TRANSFORM
from ..config import Config
from ..errors import ClocksmithError
from ..files import (
    CHECKSUM_FILE,
    CONFIG_FILE,
    HISTORY_FILE,
    METRICS_FILE,
    PREPROCESSOR_FILE,
    RUN_FILE,
)
from ..models.files import SHAPE_FILE, SKLEARN_FILE, WEIGHTS_FILE, XGBOOST_FILE
from ..models.numeric import ARRAY_FILE, numeric_state

logger = logging.getLogger(__name__)

MODEL_CARD = "MODEL_CARD.md"

REQUIRED = (CONFIG_FILE, RUN_FILE, PREPROCESSOR_FILE)
OPTIONAL = (
    METRICS_FILE,
    HISTORY_FILE,
    TRANSFORM,
    WEIGHTS_FILE,
    SHAPE_FILE,
    XGBOOST_FILE,
)
ALLOWED = frozenset((*REQUIRED, *OPTIONAL, MODEL_CARD, ARRAY_FILE))
# Fixed timestamps make an archive's bytes, and so its checksum, depend only
# on its contents.
_TIMESTAMP = (2020, 1, 1, 0, 0, 0)


@dataclass(frozen=True)
class PublishedClock:
    """A clock that :func:`fetch_clock` can download by name."""

    title: str
    description: str
    reference: str
    url: str | None = None
    sha256: str | None = None


CLOCKS: dict[str, PublishedClock] = {
    "timeflies": PublishedClock(
        title="TimeFlies",
        description=(
            "Drosophila melanogaster head, single-nucleus RNA-seq: predicts day 5, 30, 50 or 70"
        ),
        reference="Tennant et al., Scientific Reports (2026), doi:10.1038/s41598-026-48613-0",
    ),
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _portable_config(run_dir: Path) -> bytes:
    """Return the run's configuration with the machine-specific paths reset."""
    config = Config.from_dict(yaml.safe_load((run_dir / CONFIG_FILE).read_text("utf-8")))
    portable = Config().with_overrides(
        {
            "data.target": config.data.target,
            "data.layer": config.data.layer,
            "data.batch_corrected": config.data.batch_corrected,
            "model.name": config.model.name,
            "model.task": config.model.task,
            "cnn": config.to_dict()["cnn"],
            "gene_cnn": config.to_dict()["gene_cnn"],
            "mlp": config.to_dict()["mlp"],
            "seed": config.seed,
            "normalize": config.normalize,
            "target_sum": config.target_sum,
        }
    )
    return yaml.safe_dump(portable.to_dict(), sort_keys=False).encode()


def _model_card(run_dir: Path, title: str, description: str) -> bytes:
    config = Config.from_dict(yaml.safe_load((run_dir / CONFIG_FILE).read_text("utf-8")))
    record = json.loads((run_dir / RUN_FILE).read_text("utf-8"))
    metrics_file = run_dir / METRICS_FILE
    held_out = json.loads(metrics_file.read_text("utf-8")) if metrics_file.exists() else {}
    preprocessor = json.loads((run_dir / PREPROCESSOR_FILE).read_text("utf-8"))
    classes = preprocessor.get("classes")

    names = ("accuracy", "f1", "auc", "expected_value_mae", "mae", "rmse", "r2")
    scores = [
        f"| {name} | {held_out[name]:.4f} |" for name in names if held_out.get(name) is not None
    ]
    baselines = [
        f"| {name} | {values.get('accuracy', values.get('mae', float('nan'))):.4f} |"
        for name, values in held_out.get("baselines", {}).items()
    ]
    lines = [
        f"# {title}",
        "",
        description,
        "",
        "## What it predicts",
        "",
        f"- Target: `{config.data.target}` ({config.model.task})",
        f"- Classes: {', '.join(classes)}" if classes else "- A number",
        f"- Genes: {record['n_genes']:,}; cells must have raw counts for them",
        f"- Model: `{config.model.name}`",
        f"- Trained on {record['n_train_cells']:,} cells "
        f"({record['n_validation_cells']:,} more for validation)",
        f"- Built with clocksmith {record.get('clocksmith', '?')} on {record['created'][:10]}",
        "",
        "## Scores on held-out cells",
        "",
        "| Metric | Value |",
        "|---|---|",
        *(scores or ["| (not evaluated) | |"]),
    ]
    if baselines:
        lines += ["", "Predictors that ignore biology, for comparison:", ""]
        lines += ["| Baseline | Accuracy or MAE |", "|---|---|", *baselines]
    lines += [
        "",
        "## Before applying it to new data",
        "",
        "Predicted age on a new dataset is shifted by everything that differs from "
        "the training data. Score control cells of known ages from the same "
        "experiment first. If the clock fails to distinguish and order control "
        "ages, investigate that failure before interpreting group differences. "
        "Compare groups only against "
        "controls of the same age measured alongside them, with "
        "`clocksmith acceleration`.",
        "",
    ]
    return "\n".join(lines).encode()


def export_clock(
    run_dir: str | Path,
    archive: str | Path,
    *,
    name: str,
    description: str = "",
    trust_local_estimator: bool = False,
) -> str:
    """Pack a trained run into an archive that :func:`fetch_clock` can load.

    The archive holds the configuration (with local paths removed), fitted
    preprocessing, weights, scores and a model card, but no cells: per-cell
    predictions stay behind.

    Parameters
    ----------
    run_dir
        A directory written by :func:`clocksmith.train`.
    archive
        Where to write the ``.zip``.
    name, description
        Title and one-paragraph description for the model card.

    trust_local_estimator
        Convert a trusted local built-in estimator to numerical arrays.
        Loading a local joblib file can execute code. Never enable for untrusted input.

    Returns
    -------
    str
        The archive's SHA-256 checksum, to publish next to it.
    """
    run_dir, archive = Path(run_dir), Path(archive)
    if (run_dir / SKLEARN_FILE).exists() and not trust_local_estimator:
        raise ClocksmithError(
            "A local scikit-learn estimator can contain executable pickle code. "
            "For a model you trained, use trust_local_estimator=True for numerical export."
        )
    missing = [file for file in REQUIRED if not (run_dir / file).exists()]
    if missing:
        raise ClocksmithError(f"{run_dir} is not a complete run: {missing} missing")

    cfg = Config.from_dict(yaml.safe_load((run_dir / CONFIG_FILE).read_text("utf8")))
    if cfg.model.adapter:
        raise ClocksmithError("Custom models require external code and cannot be distributed")
    if cfg.data.batch_corrected and not (run_dir / TRANSFORM).is_file():
        raise ClocksmithError("A corrected model requires a frozen scVI transform for export")
    if not (
        ((run_dir / WEIGHTS_FILE).is_file() and (run_dir / SHAPE_FILE).is_file())
        or (run_dir / XGBOOST_FILE).is_file()
        or (run_dir / SKLEARN_FILE).is_file()
    ):
        raise ClocksmithError("Missing trained model weights")
    record = json.loads((run_dir / RUN_FILE).read_text("utf8"))
    safe = (
        "created",
        "task",
        "target",
        "model",
        "clocksmith",
        "packages",
        "python",
        "n_genes",
        "n_train_cells",
        "n_validation_cells",
        "batch_corrected",
        "best_epoch",
    )
    contents = {
        RUN_FILE: json.dumps({k: record[k] for k in safe if k in record}, sort_keys=True).encode(),
        CONFIG_FILE: _portable_config(run_dir),
        MODEL_CARD: _model_card(run_dir, name, description),
    }
    if (run_dir / SKLEARN_FILE).is_file():
        import joblib

        contents[ARRAY_FILE] = numeric_state(joblib.load(run_dir / SKLEARN_FILE), cfg.model.name)
    for file in (*REQUIRED, *OPTIONAL):
        if file not in contents and (run_dir / file).exists():
            contents[file] = (run_dir / file).read_bytes()

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as packed:
        for file in sorted(contents):
            info = zipfile.ZipInfo(file, date_time=_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            packed.writestr(info, contents[file])
    data = buffer.getvalue()
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_bytes(data)
    return _sha256(data)


def cache_dir() -> Path:
    """Return the folder that downloaded clocks are kept in."""
    configured = os.environ.get("CLOCKSMITH_CACHE")
    return Path(configured) if configured else Path.home() / ".cache" / "clocksmith"


def _read_source(source: str) -> bytes:
    """Read a local path or a URL."""
    path = Path(source)
    if path.exists():
        return path.read_bytes()
    scheme = urllib.parse.urlparse(source).scheme
    if scheme not in ("http", "https", "file"):
        raise ClocksmithError(f"{source} is not a file, a URL or a published clock")
    try:
        with urllib.request.urlopen(source, timeout=60) as response:
            data: bytes = response.read()
    except OSError as error:
        raise ClocksmithError(f"Could not download {source}: {error}") from error
    return data


def _resolve(source: str | Path, sha256: str | None) -> tuple[str, str | None]:
    """Return the location to read and the checksum to expect."""
    text = str(source)
    if text in CLOCKS:
        published = CLOCKS[text]
        if published.url is None:
            raise ClocksmithError(
                f"{published.title} has not been published yet. Pass the path of an "
                "archive written by export_clock instead."
            )
        return published.url, sha256 or published.sha256
    looks_like_file = Path(text).exists() or "://" in text or text.endswith(".zip")
    if not looks_like_file:
        raise ClocksmithError(
            f"'{text}' is not a published clock, a file or a URL. "
            f"Published clocks: {', '.join(sorted(CLOCKS))}"
        )
    return text, sha256


def _extract(data: bytes, target: Path) -> None:
    """Unpack a flat archive of known files into ``target``."""
    with zipfile.ZipFile(io.BytesIO(data)) as packed:
        names = packed.namelist()
        if len(set(names)) != len(names):
            raise ClocksmithError("Repeated files in clock archive")
        unexpected = [name for name in names if name not in ALLOWED]
        if unexpected:
            raise ClocksmithError(f"The archive contains files a clock never holds: {unexpected}")
        missing = [file for file in REQUIRED if file not in names]
        if missing:
            raise ClocksmithError(f"The archive is not a clock: {missing} missing")
        # Every allowed name is a bare file name, so nothing lands outside target.
        for name in names:
            (target / name).write_bytes(packed.read(name))


def _cached(digest: str) -> Path | None:
    folder = cache_dir() / f"clock-{digest}"
    if not folder.exists():
        return None
    source = folder / "source.zip"
    error = ClocksmithError(f"Damaged clock cache entry {folder}. Move it aside and fetch again.")
    if not source.is_file() or _sha256(source.read_bytes()) != digest:
        raise error
    with zipfile.ZipFile(source) as archive:
        for name in archive.namelist():
            path = folder / name
            if name not in ALLOWED or not path.is_file() or path.read_bytes() != archive.read(name):
                raise error
    if (folder / SKLEARN_FILE).exists() or any(
        (folder / name).exists() and name not in archive.namelist() for name in ALLOWED
    ):
        raise error
    return folder


def fetch_clock(source: str | Path, *, sha256: str | None = None) -> Path:
    """Return a run directory for a published clock, an archive or a URL.

    Parameters
    ----------
    source
        A published clock's name (``"timeflies"``), the path of an archive
        written by :func:`export_clock`, or its URL.
    sha256
        The archive's expected checksum. Published clocks carry their own;
        give it for a URL, so a changed or corrupted download is refused.

    Returns
    -------
    pathlib.Path
        A directory to pass to :func:`clocksmith.predict` and the like.
    """
    location, expected = _resolve(source, sha256)
    if expected is None and "://" in location and not location.startswith("file:"):
        logger.warning("No checksum given for %s; the download cannot be verified", location)

    if expected is not None:
        expected = expected.lower()
        if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise ClocksmithError("Invalid SHA-256 checksum")
        cached = _cached(expected)
        if cached is not None:
            return cached

    data = _read_source(location)
    digest = _sha256(data)
    if expected is not None and digest != expected.lower():
        raise ClocksmithError(
            f"The checksum of {location} is {digest}, not {expected}: the file is not "
            "the one expected, or was damaged in transit"
        )
    ready = _cached(digest)
    if ready is not None:
        return ready
    target = cache_dir() / f"clock-{digest}"

    cache_dir().mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(dir=cache_dir(), prefix=".partial-"))
    try:
        _extract(data, scratch)
        (scratch / CHECKSUM_FILE).write_text(digest + "\n", encoding="utf-8")
        (scratch / "source.zip").write_bytes(data)
        try:
            scratch.rename(target)
        except OSError:
            # A second caller may have filled this cache entry in the meantime.
            if _cached(digest) is None:
                raise
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)
    logger.info("Unpacked %s into %s", location, target)
    return target
