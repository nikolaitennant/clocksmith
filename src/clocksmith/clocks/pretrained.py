"""Versioned, checksum-pinned distribution of single clocks and frozen ensembles."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np

from ..data.prepare import Preprocessor
from ..errors import ClocksmithError
from ..files import PREPROCESSOR_FILE
from ..studies.transfer import Clock, load_clock
from .archive import _read_source, export_clock, fetch_clock

MANIFEST = "pretrained.json"


def _write(folder: Path, clock: Clock, card: dict[str, Any], trust: bool) -> str:
    members = []
    for i, (run, weight) in enumerate(zip(clock.runs, clock.weights, strict=True)):
        filename = f"fit-{i + 1:03d}.zip"
        prep = Preprocessor.load(run / PREPROCESSOR_FILE)
        if prep.target != card["target"] or prep.task != card["task"]:
            raise ClocksmithError("All members must predict the same target and task")
        digest = export_clock(
            run,
            folder / filename,
            name=card["recipe"],
            description=card["description"],
            trust_local_estimator=trust,
        )
        members.append({"file": filename, "sha256": digest, "weight": float(weight)})
    card["members"] = members
    data = (json.dumps(card, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    digest = hashlib.sha256(data).hexdigest()
    (folder / MANIFEST).write_bytes(data)
    (folder / "SHA256SUMS").write_text(
        f"{digest}  {MANIFEST}\n" + "".join(f"{m['sha256']}  {m['file']}\n" for m in members),
        encoding="utf8",
    )
    return digest


def package_clock(
    clock: Clock | str | Path,
    destination: str | Path,
    *,
    name: str,
    version: str,
    species: str,
    tissue: str,
    units: str,
    citation: str,
    license: str,
    description: str,
    trust_local_estimator: bool = False,
) -> str:
    """Write a versioned local distribution and return the manifest SHA-256.

    Give a saved run or study and a new destination folder. Explicit permission
    is needed to deserialize local scikit-learn files for numerical export.
    Review all supplied metadata and distribution rights before sharing.
    """
    if not isinstance(clock, Clock):
        clock = load_clock(clock)
    fields = (name, version, species, tissue, units, citation, license, description)
    if not all(field.strip() for field in fields) or units == "unspecified":
        raise ClocksmithError("Supply complete model metadata, license and units")
    if clock.card["units"] not in ("unspecified", units):
        raise ClocksmithError("The declared units disagree with this clock")
    folder = Path(destination)
    if folder.exists():
        raise ClocksmithError("Choose a new destination for each model version")
    card = {
        k: clock.card.get(k)
        for k in (
            "target",
            "task",
            "preprocessing",
            "sample",
            "aggregation",
            "cell_type",
            "ages",
            "layer",
        )
    }
    card.update(
        format="clocksmith-pretrained-1",
        recipe=name,
        version=version,
        units=units,
        details={"species": species, "tissue": tissue},
        citation=citation,
        license=license,
        description=description,
    )
    folder.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(dir=folder.parent))
    try:
        digest = _write(scratch, clock, card, trust_local_estimator)
        scratch.rename(folder)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)
    return digest


def load_pretrained(source: str | Path, *, sha256: str | None = None) -> Clock:
    """Load a local model folder or a pinned HTTPS manifest with adjacent weights.

    For a remote source supply the SHA-256 obtained from the author separately.
    No credentials, downloaded Python factories or training rosters are required.
    """
    location = str(source)
    remote = "://" in location
    if remote and (not location.startswith("https://") or not sha256):
        raise ClocksmithError("Use an HTTPS manifest with an independently verified SHA-256")
    if not remote and Path(source).is_dir():
        location = str(Path(source) / MANIFEST)
    data = _read_source(location)
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256.lower():
        raise ClocksmithError("Pretrained manifest checksum mismatch")
    card = json.loads(data)
    if card.get("format") != "clocksmith-pretrained-1" or not card.get("members"):
        raise ClocksmithError("Invalid pretrained clock manifest")
    paths = []
    weights = []
    for i, member in enumerate(card["members"]):
        name = f"fit-{i + 1:03d}.zip"
        if member.get("file") != name or not re.fullmatch(
            "[a-f0-9]{64}", str(member.get("sha256"))
        ):
            raise ClocksmithError("Invalid pretrained clock component")
        url = urllib.parse.urljoin(location, name) if remote else str(Path(location).parent / name)
        path = fetch_clock(url, sha256=member["sha256"])
        prep = Preprocessor.load(path / PREPROCESSOR_FILE)
        if (prep.task, prep.target) != (card["task"], card["target"]):
            raise ClocksmithError("Inconsistent prediction task or target")
        weight = float(member["weight"])
        if not np.isfinite(weight) or weight <= 0:
            raise ClocksmithError("Weights must be finite and positive")
        weights.append(weight)
        paths.append(path)
    card["training_samples"] = []
    return Clock(tuple(paths), tuple(weights), card)
