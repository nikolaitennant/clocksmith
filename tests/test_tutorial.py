"""The tutorial notebook runs from top to bottom."""

import json
from pathlib import Path

NOTEBOOK = Path(__file__).parents[1] / "examples" / "tutorial.ipynb"


def _code(cell: dict) -> str:
    """A cell's code without the lines that only display a figure, which need IPython."""
    lines = "".join(cell["source"]).splitlines()
    return "\n".join(line for line in lines if not line.startswith(("from IPython", "Image(")))


def test_the_tutorial_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]

    namespace: dict[str, object] = {}
    for cell in cells:
        if cell["cell_type"] == "code":
            exec(_code(cell), namespace)

    assert (tmp_path / "results" / "fly_heads" / "summary.csv").exists()
