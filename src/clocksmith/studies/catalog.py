"""Built-in models, reproducible research recipes and study files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ..errors import ConfigError
from .engine import Benchmark, run_plan
from .plan import Plan, plan
from .study import Study, prepare

_MODELS = {
    "ridge": "L2 linear model or logistic classifier",
    "lasso": "Sparse L1 linear model or logistic classifier",
    "elastic_net": "L1 and L2 regularized model",
    "ordinal": "Cumulative logistic thresholds for numeric age classes",
    "linear": "Ordinary least squares for continuous ages (regression)",
    "logistic": "Logistic classifier (legacy name for linear in regression)",
    "random_forest": "Forest of decision trees",
    "xgboost": "Gradient-boosted trees (optional)",
    "mlp": "Fully connected neural network",
    "gated_mlp": "Fully connected network with a gated first projection",
    "cnn": "TimeFlies network with genes as channels",
    "gene_cnn": "Convolution sliding along the gene axis",
}
_FLY = "https://doi.org/10.1038/s41598-026-48613-0"
_GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc="
_RECIPES = {
    "TimeFlies": ("fly head", "library", _FLY),
    "LateBloomer": ("AFCA fly head", "library", _FLY),
    "BrainWave": ("fly brain", "library", _GEO + "GSE107451"),
    "EarlyBird": ("worm", "time course", _GEO + "GSE208154"),
    "HickoryDickory": ("mouse brain", "mouse", "https://doi.org/10.1038/s41586-020-2496-1"),
    "PeterPan": ("naked mole-rat skin", "animal", _GEO + "GSE152886"),
}


def catalog() -> dict[str, Any]:
    """Return available models and linked research recipes without downloading weights."""
    recipes = {}
    for name, (tissue, unit, source) in _RECIPES.items():
        file = "timeflies_libraries" if name in {"TimeFlies", "LateBloomer"} else "clock_collection"
        recipes[name] = {
            "data": tissue,
            "test_group": unit,
            "source": source,
            "example": f"examples/{file}.py",
            "weights": "research recipe only",
        }
    return {
        "models": dict(_MODELS),
        "recipes": recipes,
        "architectures": ["small", "medium", "large", "timeflies"],
        "adapters": ["sklearn", "torch"],
    }


def _cohort(
    path: str | Path, *, data: str | Path | None = None, output: str | Path | None = None
) -> tuple[Study, dict[str, Any]]:
    """Prepare the cohort even when its design cannot support model fitting."""
    file = Path(path).resolve()
    try:
        recipe = yaml.safe_load(file.read_text("utf8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse study YAML. {exc}") from exc
    keys = {"data", "prepare", "bulk", "benchmark"}
    if not isinstance(recipe, dict) or set(recipe) - keys:
        raise ConfigError(f"Use only these study sections {sorted(keys)}")
    if not data and not recipe.get("data"):
        raise ConfigError("An in-memory study needs the original input. Supply --data.")
    source = Path(data).resolve() if data else file.parent / recipe["data"]
    try:
        settings = dict(recipe.get("prepare", {}))
        if settings.get("metadata"):
            settings["metadata"] = file.parent / settings["metadata"]
        study = prepare(source, **settings)
        if recipe.get("bulk") is not None:
            study = study.bulk(**recipe["bulk"])
        options = dict(recipe.get("benchmark", {}))
        options["output"] = (
            Path(output).resolve()
            if output
            else file.parent / options.get("output", "results/study")
        )
        return study, options
    except TypeError as exc:
        raise ConfigError(f"Invalid study setting. {exc}") from exc


def read_plan(
    path: str | Path, *, data: str | Path | None = None, output: str | Path | None = None
) -> Plan:
    """Load a safe YAML file with paths relative to the file, expanding all defaults."""
    study, settings = _cohort(path, data=data, output=output)
    try:
        return plan(study, **settings)
    except TypeError as exc:
        raise ConfigError(f"Invalid benchmark setting. {exc}") from exc


def review_file(path: str | Path, **options: Any) -> Path:
    """Produce a review before the user has selected a validation design."""
    study, settings = _cohort(path, **options)
    root = Path(settings["output"])
    if (root / "study.sha256").is_file():
        root = root / "preview"
    if study.parent:
        study.parent.report(root / "input-cells")
    study.report(root)
    return root / "review.html"


def run_study(path: str | Path, **options: Any) -> Benchmark:
    """Run or resume a file-based study from Python, using the CLI implementation."""
    return run_plan(read_plan(path, **options))


def gallery(folder: str | Path, *, checkout: str | Path | None = None) -> Path:
    """Build an offline index of local reports, recipe sources and architecture references."""
    import json
    import os
    from html import escape
    from urllib.parse import quote

    from ..launcher import _source
    from .report.common import page

    path = Path(folder).resolve()
    path.mkdir(exist_ok=True, parents=True)
    source = Path(checkout).resolve() if checkout else _source()

    def link(dest: Path, label: str) -> str:
        if not dest.exists():
            return escape(label)
        try:
            url = quote(Path(os.path.relpath(dest, path)).as_posix())
        except ValueError:
            url = dest.as_uri()
        return f'<a href="{escape(url)}">{escape(label)}</a>'

    reports = []
    for manifest in sorted(path.rglob("clock.json")):
        root = manifest.parent
        if not (root / "scores.json").is_file() or not (root / "index.html").is_file():
            continue
        scores = json.loads((root / "scores.json").read_text("utf8"))
        card = json.loads(manifest.read_text("utf8"))
        label = str(root.relative_to(path))
        key = "unit_accuracy" if card["task"] == "classification" else "unit_mae"
        metric = (
            f"{scores[key]:.1%} sample accuracy"
            if key == "unit_accuracy"
            else f"{scores[key]:.2f} {escape(card['units'])} absolute error"
        )
        context = " · ".join(escape(str(v)) for v in card.get("details", {}).values())
        reports.append(f"""<div><b>{escape(card["task"])}</b>
<h3>{link(root / "index.html", label)} &nbsp; · &nbsp; {metric}</h3>
<p>{context}</p><p>{len(card["training_samples"])} samples ·
{escape(card["recipe"])} leads validation · {link(root / "review.html", "Review cohort")} ·
{link(root / "methods.md", "Methods")} · {link(root / "model-card.md", "Model card")}</p></div>""")
    body = "<p>Train and test clocks from single-cell and single-nucleus expression data.</p>"
    body += " · ".join(
        [
            link(source / "examples/build-a-clock.ipynb", "Start a notebook"),
            link(source / "docs/guide/studies.md", "Study guide"),
            link(source / "examples/study.yaml", "Example study plan"),
        ]
    )
    if reports:
        body += (
            "<h2>Local studies</h2><p>Outer scores describe the fold-specific "
            "selections. Compare only studies with the same target, data and partitions.</p>"
            + "".join(reports)
        )
    body += (
        "<h2>Six research recipes</h2><p>These examples include training "
        "code and source links. They have no released weights.</p>"
    )
    for name, entry in catalog()["recipes"].items():
        body += f"""<div><b>{entry["data"]}</b><h3>{name}</h3>
<p>Test by {entry["test_group"]} · <a href="{entry["source"]}">Source</a> ·
{link(source / entry["example"], entry["example"])}</p></div>"""
    body += (
        "<h2>Models</h2><div><dl>"
        + "".join(f"<dt><strong>{k}</strong></dt><dd>{v}</dd>" for k, v in _MODELS.items())
        + "</dl></div>"
    )
    body += link(source / "docs/guide/models.md", "Architecture settings")
    return page(path / "catalog.html", "Clocksmith", body, [])
