"""Check the installed launcher outside a checkout without opening a desktop window."""

import contextlib
import http.client
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def server_info(process, runtime):
    for _ in range(600):
        if process.poll() is not None:
            raise RuntimeError(f"Clocksmith launcher exited with status {process.returncode}")
        for path in runtime.glob("clocksmith-*/jpserver-*.json"):
            with contextlib.suppress(OSError, json.JSONDecodeError):
                info = json.loads(path.read_text(encoding="utf8"))
                start = path.with_name(path.stem + "-open.html")
                if (info["pid"] == process.pid or os.name == "nt") and start.is_file():
                    return info
        time.sleep(0.25)
    raise TimeoutError("Clocksmith did not finish starting")


def request(info, path, *, authenticated=True, method="GET"):
    conn = http.client.HTTPConnection("127.0.0.1", info["port"], timeout=15)
    headers = {"Authorization": "token " + info["token"]} if authenticated else {}
    try:
        conn.request(method, path, headers=headers)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def check_server(tmp, root):
    from clocksmith.launcher import BOOKS

    runtime = tmp / "runtime"
    env = {
        **os.environ,
        "JUPYTER_RUNTIME_DIR": str(runtime),
        "JUPYTER_CONFIG_DIR": str(tmp / "cfg"),
    }
    cmd = [sys.executable, "-I", "-m", "clocksmith", "launch", "--no-browser", "--workspace", root]
    # Jupyter can spawn helpers that inherit its working directory. On Windows
    # those processes can lock the scratch directory after the server shuts down.
    # Use a stable location outside both the scratch directory and the checkout.
    cwd = Path(sys.base_prefix) if os.name == "nt" else tmp
    # Jupyter logs can contain credentials. Keep them out of CI and terminal output.
    with subprocess.Popen(
        cmd, cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ) as process:
        info = None
        try:
            info = server_info(process, runtime)
            assert info["hostname"] == "127.0.0.1"
            assert info["token"]
            assert Path(info["root_dir"]).resolve() == root.resolve()
            path = "/lab/tree/examples/quickstart.ipynb"
            start = next(runtime.glob("clocksmith-*/jpserver-*-open.html"))
            if path not in start.read_text(encoding="utf8"):
                raise AssertionError("Expected a direct link to the quickstart notebook")
            status, _ = request(info, "/api/contents/examples", authenticated=False)
            assert status in (302, 403), status
            assert request(info, path)[0] == 200
            for book in BOOKS:
                assert request(info, "/api/contents/examples/" + book + "?content=0")[0] == 200
            status, data = request(info, "/api/kernelspecs")
            assert status == 200
            python = json.loads(data)["kernelspecs"]["python3"]["spec"]["argv"][0]
            assert Path(python) == Path(sys.executable)
            again = subprocess.run(
                cmd, cwd=cwd, env=env, capture_output=True, timeout=90, check=True
            )
            assert b"already running" in again.stdout
        finally:
            if info and info.get("token"):
                with contextlib.suppress(OSError, http.client.HTTPException):
                    request(info, "/api/shutdown", method="POST")
            if info:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=15)
            if process.poll() is None:
                process.terminate()
    sys.stdout.write("Local login, direct notebook launch, kernel and reuse passed\n")


def run_book(name):
    book = json.loads(Path(name).read_text(encoding="utf8"))
    scope = {}
    for cell in book["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), f"{name} {cell['id']}", "exec"), scope)
    return scope


def check_controls(root):
    import anndata as ad
    import numpy as np
    import pandas as pd

    counts = np.random.default_rng(2).poisson(2, (72, 24)).astype(np.float32)
    obs = pd.DataFrame(
        {"age": np.repeat([5, 15, 30], 24), "animal": np.repeat([f"a{i}" for i in range(12)], 6)},
        index=[f"c{i}" for i in range(len(counts))],
    )
    cells = ad.AnnData(counts, obs=obs)
    cells.layers["counts"] = counts.copy()
    cells.write_h5ad(root / "data" / "example.h5ad")
    with contextlib.chdir(root / "examples"):
        scope = run_book("check-data.ipynb")
        scope["inspect_columns"]()
        assert scope["layer"].value is None
        scope["check_data"]()
        assert not any((root / "results").iterdir())
        for key, value in [
            ("age", "age"),
            ("sample", "animal"),
            ("layer", "counts"),
            ("units", "days"),
        ]:
            scope[key].value = value
        scope["check_data"]()
        assert list(root.glob("results/check-*/review.html"))


def check_examples(root):
    from clocksmith.launcher import BOOKS

    with contextlib.chdir(root / "examples"):
        for name in BOOKS:
            if name == "check-data.ipynb":
                continue
            with contextlib.redirect_stdout(io.StringIO()):
                result = run_book(name)
            if name == "timeflies-paper.ipynb":
                assert not result["TRAIN"]
            sys.stdout.write(f"Ran {name}\n")
    for report in ("quickstart", "validation/dates", "validation/intervals"):
        assert (root / "results" / report / "index.html").is_file()


if __name__ == "__main__":
    from clocksmith.shortcuts import install

    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        root = tmp / "My project"
        link = install(root, directory=tmp / "Shortcuts")
        assert link.exists()
        if sys.platform == "darwin":
            subprocess.run(["/usr/bin/codesign", "--verify", "--strict", link], check=True)
        sys.stdout.write(f"{link.name} created in a temporary directory\n")
        check_server(tmp, root)
        if "--ui-only" not in sys.argv:
            for key in tuple(os.environ):
                if key.startswith("CLOCKSMITH_"):
                    del os.environ[key]
            os.environ.update(
                CLOCKSMITH_WORKSPACE=str(root),
                CLOCKSMITH_CACHE=str(tmp / "cache"),
                MPLBACKEND="Agg",
                OMP_NUM_THREADS="2",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                check_controls(root)
            sys.stdout.write("File selection, layer choice and data check passed\n")
            check_examples(root)
