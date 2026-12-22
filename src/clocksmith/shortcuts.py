"""Install an opt-in per-user shortcut for the current Python environment."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .errors import ClocksmithError

_ICONS = Path(__file__).with_name("icons")


def _run(command: list[str], **env: str) -> None:
    result = subprocess.run(command, env={**os.environ, **env}, capture_output=True, check=False)
    if result.returncode:
        raise ClocksmithError(f"Could not install the shortcut with {command[0]}")


def _mac(target: Path, args: list[str]) -> None:
    command = shlex.join(args) + " </dev/null >/dev/null 2>&1 &"
    check = "test -x " + shlex.quote(args[0]) + " && echo yes || echo no"
    script = (
        f'if (do shell script {json.dumps(check, ensure_ascii=False)}) is "yes" then\n'
        f"do shell script {json.dumps(command, ensure_ascii=False)}\n"
        'else\ndisplay alert "Reinstall Clocksmith in the new Python environment."\nend if'
    )
    _run(["/usr/bin/osacompile", "-o", str(target), "-e", script])
    shutil.copyfile(_ICONS / "Clocksmith.icns", target / "Contents/Resources/applet.icns")
    # Re-seal the locally generated bundle after replacing the generic script icon.
    _run(["/usr/bin/codesign", "--force", "--sign", "-", str(target)])


def _windows(target: Path, args: list[str]) -> None:
    powershell = Path(os.environ["SYSTEMROOT"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    script = """
    $ErrorActionPreference = 'Stop'
    $link = (New-Object -ComObject WScript.Shell).CreateShortcut($env:CS_LINK)
    $link.TargetPath = $env:CS_PYTHON
    $link.Arguments = $env:CS_ARGS
    $link.IconLocation = $env:CS_ICON
    $link.WorkingDirectory = $HOME
    $link.WindowStyle = 7
    $link.Save()
    """
    _run(
        [str(powershell), "-NoProfile", "-NonInteractive", "-Command", script],
        CS_LINK=str(target),
        CS_ICON=str(_ICONS / "Clocksmith.ico") + ",0",
        CS_PYTHON=args[0],
        CS_ARGS=subprocess.list2cmdline(args[1:]),
    )


def _linux(target: Path, args: list[str]) -> None:
    def quote(arg: str) -> str:
        escaped = "".join(("\\" if c in '\\"$' + chr(96) else "") + c for c in arg)
        return '"' + escaped.replace("\\", "\\\\").replace("%", "%%") + '"'

    icon = str(_ICONS / "Clocksmith.png").replace("\\", "\\\\")
    target.write_text(
        "[Desktop Entry]\nName=Clocksmith\nType=Application\nTerminal=false\n"
        f"Icon={icon}\n"
        "Categories=Science;Education;\nExec=" + " ".join(map(quote, args)) + "\n",
        encoding="utf8",
    )
    target.chmod(0o755)


def install(root: Path, *, directory: Path | None = None) -> Path:
    """Create a shortcut without changing login items or replacing unrelated apps."""
    args = [sys.executable, "-I", "-m", "clocksmith", "launch", "--workspace", str(root)]
    if any("\n" in arg or "\r" in arg for arg in args):
        raise ClocksmithError("Choose a project and environment without newlines in the path.")
    if sys.platform == "darwin":
        folder = directory or Path.home() / "Applications"
        name, build = "Clocksmith.app", _mac
    elif sys.platform == "win32":
        folder = directory or Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs"
        name, build = "Clocksmith.lnk", _windows
    elif sys.platform.startswith("linux"):
        data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
        folder = directory or data / "applications"
        name, build = "clocksmith.desktop", _linux
    else:
        raise ClocksmithError("Use clocksmith launch directly on this system.")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if target.exists() or target.is_symlink():
        raise ClocksmithError(f"{target} already exists. Move it aside to install a new shortcut.")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / name
        build(path, args)
        path.rename(target)
    return target
