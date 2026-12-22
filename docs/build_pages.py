"""Build the public manual into a new, locally reviewable directory."""

import re
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

DOCS = Path(__file__).resolve().parent
PUBLIC = re.compile(
    r"(?:(?:guide/|reference/)?[\w-]+\.html|objects\.inv|searchindex\.js|"
    r"_static/(?:scripts/|styles/)?[\w.-]+\.(?:css|js|svg|png|LICENSE\.txt))"
)
PRIVATE = re.compile(
    rb"(_modules/|_sources/|github\.com/nikolaitennant/clocksmith[-_]|"
    rb"/Users/|/home/|[A-Z]:\\(?:Users|Research)\\|timeflies-analysis|"
    rb"BEGIN [A-Z ]*PRIVATE KEY|gh[pousr]_[A-Za-z0-9]{20,})",
    re.IGNORECASE,
)


def build(destination: Path) -> None:
    """Copy only reviewed Sphinx file types, never the checkout or build cache."""
    release = version("clocksmith")
    if not re.fullmatch(r"\d+\.\d+\.\d+", release):
        release = "development"
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        html = root / "html"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sphinx",
                "-W",
                "--keep-going",
                "-b",
                "html",
                "-d",
                str(root / "cache"),
                "-D",
                f"release={release}",
                "-D",
                f"version={release}",
                str(DOCS),
                str(html),
            ],
            check=True,
        )
        site = root / "public"
        for path in sorted(html.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Unexpected link in documentation build: {path.name}")
            if not path.is_file() or path.name == ".buildinfo" or path.suffix == ".map":
                continue
            name = path.relative_to(html).as_posix()
            if not PUBLIC.fullmatch(name) or PRIVATE.search(path.read_bytes()):
                raise ValueError(f"Review before publishing: {name}")
            target = site / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        for name in ["index.html", "searchindex.js", "timeflies.html", "reference/api.html"]:
            if not (site / name).is_file():
                raise ValueError(f"Missing required page or index: {name}")
        (site / ".nojekyll").touch()
        shutil.copytree(site, destination)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python docs/build_pages.py NEW_DIRECTORY")
    build(Path(sys.argv[1]))
