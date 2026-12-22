"""Start a local notebook workspace from a checkout or an installed wheel."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import webbrowser
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path

from .errors import ClocksmithError

BOOKS = (
    "quickstart.ipynb",
    "build-a-clock.ipynb",
    "check-data.ipynb",
    "transfer.ipynb",
    "validate-a-clock.ipynb",
    "compare-clocks.ipynb",
    "timeflies-paper.ipynb",
)
SUPPORT = (
    "paper_panels.py",
    "paper_figures.py",
    "timeflies_accuracy.py",
    "timeflies_libraries.py",
    "clock_collection.py",
    "grouped_pilots.py",
    "prepare_public.py",
    "queue.yaml",
    "study.yaml",
)


def _source() -> Path:
    package = Path(__file__).parent
    bundled = package / "_starter"
    # An editable install reads the original examples beside the source tree.
    return bundled if bundled.is_dir() else package.parents[1]


def prepare_workspace(root: Path) -> None:
    """Seed a dedicated project, preserving all existing work on subsequent launches."""
    source = _source()
    files = [Path("examples") / name for name in (*BOOKS, *SUPPORT)]
    files.extend([Path("docs/installation.md"), Path("docs/quickstart.md")])
    files.extend(p.relative_to(source) for p in (source / "docs/guide").glob("*.md"))
    for path in files:
        if not (source / path).is_file():
            raise ClocksmithError(f"Missing launcher resource {path}. Reinstall Clocksmith.")
    root.mkdir(mode=0o700, exist_ok=True, parents=True)
    for sub in ("data", "results", "examples", "docs", "docs/guide"):
        folder = root / sub
        if folder.is_symlink():
            raise ClocksmithError(f"Choose a workspace without linked folders. Check {folder}")
        folder.mkdir(exist_ok=True)
    for path in files:
        dest = root / path
        if dest.is_symlink() or (dest.exists() and not dest.is_file()):
            raise ClocksmithError(f"Expected a regular file at {dest}")
        try:
            with dest.open("xb") as stream:
                stream.write((source / path).read_bytes())
        except FileExistsError:
            continue


def _runtime(root: Path) -> Path:
    from jupyter_core.paths import jupyter_runtime_dir

    key = hashlib.sha256(os.fsencode(root) + b"\0" + os.fsencode(sys.executable)).hexdigest()
    return Path(jupyter_runtime_dir()) / ("clocksmith-" + key[:20])


def _reuse(root: Path, runtime: Path, browser: bool) -> bool:
    from jupyter_server.serverapp import list_running_servers

    for server in list_running_servers(str(runtime)):
        if Path(server["root_dir"]).resolve() != root:
            continue
        start = runtime / f"jpserver-{int(server['pid'])}-open.html"
        if not start.is_file():
            raise ClocksmithError("Jupyter is starting. Try again in a few seconds.")
        sys.stdout.write(f"Clocksmith is already running in {root}\n")
        if not browser or not webbrowser.open(start.as_uri()):
            sys.stdout.write(f"Open this local file in your browser: {start.as_uri()}\n")
        return True
    return False


def _kernel(runtime: Path) -> None:
    """Keep notebooks in the environment that installed the launcher."""
    folder = runtime / "kernels" / "python3"
    folder.mkdir(parents=True, exist_ok=True)
    spec = {
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python 3 (Clocksmith)",
        "language": "python",
    }
    (folder / "kernel.json").write_text(json.dumps(spec), encoding="utf8")
    os.environ["JUPYTER_PATH"] = os.pathsep.join(
        filter(None, [str(runtime), os.environ.get("JUPYTER_PATH")])
    )


def launch(workspace: Path | None, *, browser: bool = True, shortcut: bool = False) -> None:
    """Open the quickstart in JupyterLab or install an optional shortcut."""
    if any(find_spec(name) is None for name in ("jupyterlab", "ipywidgets")):
        raise ClocksmithError(
            'Install the lab extra in this environment with python -m pip install ".[lab]" '
            'from the checkout, or append "[lab]" to the wheel path.'
        )
    root = (workspace or Path.home() / "Clocksmith").expanduser().resolve()
    if root in (Path.home().resolve(), Path(root.anchor)):
        raise ClocksmithError("Choose a dedicated project folder with --workspace.")
    if shortcut:
        from .shortcuts import install

        sys.stdout.write(f"Installed {install(root)}\n")
        return

    prepare_workspace(root)
    runtime = _runtime(root)
    runtime.mkdir(mode=0o700, exist_ok=True, parents=True)
    if _reuse(root, runtime, browser):
        return
    _kernel(runtime)
    os.environ["JUPYTER_RUNTIME_DIR"] = str(runtime)
    os.environ["CLOCKSMITH_WORKSPACE"] = str(root)
    from jupyterlab.labapp import LabApp

    sys.stdout.write(f"Opening Clocksmith in {root}\n")
    launch_lab: Callable[..., None] = LabApp.launch_instance
    launch_lab(
        argv=[
            "--ServerApp.ip=127.0.0.1",
            f"--ServerApp.root_dir={root}",
            "--ServerApp.base_url=/",
            f"--ServerApp.default_url=/lab/tree/examples/{BOOKS[0]}",
            f"--LabApp.default_url=/lab/tree/examples/{BOOKS[0]}",
            f"--ServerApp.open_browser={browser}",
            "--ServerApp.shutdown_no_activity_timeout=3600",
        ]
    )
