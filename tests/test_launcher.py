"""Workspace safety and CLI checks that do not require Jupyter."""

import json
import re
from pathlib import Path

import pytest

from clocksmith import ClocksmithError, cli, launcher, shortcuts


def test_seed_workspace_keeps_user_data(tmp_path):
    folder = tmp_path / "project with spaces"
    launcher.prepare_workspace(folder)
    for name in launcher.BOOKS:
        book = folder / "examples" / name
        doc = json.loads(book.read_text(encoding="utf8"))
        for cell in doc["cells"]:
            assert not cell.get("outputs")
            if cell["cell_type"] == "markdown":
                for link in re.findall(r"\]\(([^)]+)\)", "".join(cell["source"])):
                    if "://" not in link and not link.startswith("#"):
                        assert (book.parent / link.split("#")[0]).is_file(), link

    assert (folder / "docs/guide/studies.md").is_file()
    files = ["examples/build-a-clock.ipynb", "data/my.h5ad", "results/report.html"]
    for file in files:
        (folder / file).write_bytes(b"user content")
    launcher.prepare_workspace(folder)
    for file in files:
        assert (folder / file).read_bytes() == b"user content"


def test_missing_lab_instructions(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(launcher, "find_spec", lambda _: None)
    assert cli.main(["launch", "--workspace", str(tmp_path)]) == 1
    assert "[lab]" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())


def test_dedicated_workspace_required(monkeypatch):
    monkeypatch.setattr(launcher, "find_spec", lambda _: True)
    with pytest.raises(ClocksmithError, match="dedicated"):
        launcher.launch(Path.home(), shortcut=True)


def test_notebooks_must_stay_in_project(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    try:
        (folder / "examples").symlink_to(other, target_is_directory=True)
    except OSError:
        pytest.skip("Folder symlinks unavailable")
    with pytest.raises(ClocksmithError, match="linked folders"):
        launcher.prepare_workspace(folder)
    assert not any(other.iterdir())


def test_shortcut_is_opt_in_and_never_overwrites(monkeypatch, tmp_path):
    monkeypatch.setattr(shortcuts.sys, "platform", "linux")
    project = tmp_path / 'project $a "quoted" 10%'
    target = shortcuts.install(project, directory=tmp_path)
    command = target.read_text(encoding="utf8")
    assert "10%%" in command
    assert "Clocksmith.png" in command
    assert '"-I" "-m" "clocksmith" "launch" "--workspace"' in command
    with pytest.raises(ClocksmithError, match="already exists"):
        shortcuts.install(project, directory=tmp_path)
    assert target.read_text(encoding="utf8") == command
    assert not project.exists()


def test_shortcut_cli_does_not_start_server(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher, "find_spec", lambda _: True)
    installed = []
    monkeypatch.setattr(shortcuts, "install", installed.append)
    assert cli.main(["launch", "--workspace", str(tmp_path), "--install-shortcut"]) == 0
    assert installed == [tmp_path.resolve()]
    assert not any(tmp_path.iterdir())


def test_quickstart_predicts_each_animal_once(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    launcher.prepare_workspace(tmp_path)
    monkeypatch.setenv("CLOCKSMITH_WORKSPACE", str(tmp_path))
    monkeypatch.chdir(tmp_path / "examples")
    book = json.loads(Path("quickstart.ipynb").read_text(encoding="utf8"))
    scope = {}
    try:
        for cell in book["cells"]:
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), cell["id"], "exec"), scope)
        predictions = scope["result"].predictions
        assert len(predictions) == predictions["animal"].nunique() == 18
        assert predictions["clocksmith_fold"].nunique() == 3
        assert (tmp_path / "results/quickstart/index.html").is_file()
    finally:
        if "ax" in scope:
            plt.close(scope["ax"].figure)
