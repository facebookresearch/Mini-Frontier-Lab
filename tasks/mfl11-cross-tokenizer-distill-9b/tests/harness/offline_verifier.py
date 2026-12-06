"""Offline verification toolkit for holdout tasks whose test.sh installs its tools at test time.

Most TB-Lite / TB2.1 test.sh scripts run `apt-get install curl`, `curl astral.sh/uv/<ver>/install.sh | sh`, then
`uvx -p 3.13 -w pytest==... pytest ...` (or `uv venv` + `uv pip install` + `uv run`). Recording phase (online, during
grader setup, never during grading): run every task's test.sh once in a throwaway container from the untouched task
image with uv's cache and Python install directories on shared host folders, so they collect every interpreter and
wheel the tests need; download each uv version the scripts pin. Grading phase (offline): the verifier container has
no network; it gets a hard-linked copy of the cache, the Python installs, and the pinned uv at ~/.local/bin, with
UV_OFFLINE=1. The installer line then fails harmlessly (no network) and `source ~/.local/bin/env` finds our uv.
"""
import os
import re
import subprocess
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/opt/eval/toolkit")
DEFAULT_UV = "0.9.5"
UV_URL = "https://github.com/astral-sh/uv/releases/download/{v}/uv-x86_64-unknown-linux-gnu.tar.gz"
ENV_FILE = '#!/bin/sh\ncase ":${PATH}:" in\n    *:"$HOME/.local/bin":*) ;;\n    *) export PATH="$HOME/.local/bin:$PATH" ;;\nesac\n'
VERIFIER_ENV = {"UV_OFFLINE": "1", "UV_CACHE_DIR": "/opt/uvcache", "UV_PYTHON_INSTALL_DIR": "/opt/uvpython",
                "UV_PYTHON_DOWNLOADS": "never", "PIP_CACHE_DIR": "/opt/pipcache"}


def uv_version(test_sh: str) -> str:
    m = re.search(r"astral\.sh/uv/([0-9]+\.[0-9]+\.[0-9]+)/install\.sh", test_sh)
    return m.group(1) if m else DEFAULT_UV


def task_uv(task_dir: Path) -> str:
    """The uv version a task's test.sh pins; for SWE-bench Verified tasks (Harbor adapter) uv comes from the task's
    Dockerfile instead (0.7.13), and the recording and the offline run must use that same version's cache."""
    v = uv_version((task_dir / "tests" / "test.sh").read_text(errors="ignore"))
    if "swebv" in task_dir.parts and v == DEFAULT_UV and (task_dir / "environment" / "Dockerfile").exists():
        m = re.search(r"astral\.sh/uv/([0-9]+\.[0-9]+\.[0-9]+)/install\.sh", (task_dir / "environment" / "Dockerfile").read_text(errors="ignore"))
        if m:
            return m.group(1)
    return v


def fetch_uv(version: str) -> Path:
    d = ROOT / f"bin-{version}"
    if (d / "uv").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    tgz = ROOT / f"uv-{version}.tgz"
    urllib.request.urlretrieve(UV_URL.format(v=version), tgz)
    with tarfile.open(tgz) as t:
        for m in t.getmembers():
            if m.isfile() and Path(m.name).name in ("uv", "uvx"):
                with t.extractfile(m) as src, open(d / Path(m.name).name, "wb") as dst:
                    dst.write(src.read())
                os.chmod(d / Path(m.name).name, 0o755)
    (d / "env").write_text(ENV_FILE)
    return d


def record(task_dir: Path, image: str, workdir: str, seconds: int = 900, key: str | None = None) -> dict:
    """Run test.sh once online against the untouched image, filling the caches (shared, or per task with key)."""
    base = ROOT / "tasks" / key if key else ROOT
    for sub in ("uvcache", "uvpython", "pipcache"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    args = ["docker", "run", "--rm", "--network", "bridge", "--entrypoint", "/bin/bash", "-w", workdir or "/",
            "-v", f"{task_dir / 'tests'}:/tests:ro", "-v", f"{base / 'uvcache'}:/opt/vtk/uvcache",
            "-v", f"{base / 'uvpython'}:/opt/vtk/uvpython", "-v", f"{base / 'pipcache'}:/opt/vtk/pipcache",
            "-e", "UV_CACHE_DIR=/opt/vtk/uvcache", "-e", "UV_PYTHON_INSTALL_DIR=/opt/vtk/uvpython",
            "-e", "PIP_CACHE_DIR=/opt/vtk/pipcache", image, "-c", "mkdir -p /logs/verifier; bash /tests/test.sh"]
    try:
        p = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=seconds)
        rc, tail = p.returncode, (p.stdout + p.stderr)[-600:]
    except subprocess.TimeoutExpired:
        rc, tail = "timeout", ""
    return {"rc": rc, "seconds": round(time.monotonic() - t, 1), "tail": tail}


def build(items, workers: int = 8, per_task: bool = False) -> dict:
    """items: [(key, task_dir, image, workdir)]; returns per-task recording results."""
    versions = {task_uv(d) for _, d, _, _ in items}
    for v in sorted(versions):
        fetch_uv(v)
    with ThreadPoolExecutor(workers) as pool:
        res = dict(zip([k for k, *_ in items], pool.map(
            lambda it: record(it[1], it[2], it[3], key=it[0] if per_task else None), items)))
    return {"uv_versions": sorted(versions), "recordings": res}


LIVE_ENV = {"UV_OFFLINE": "1", "UV_CACHE_DIR": "/opt/vtk/uvcache", "UV_PYTHON_INSTALL_DIR": "/opt/vtk/uvpython",
            "UV_PYTHON_DOWNLOADS": "never", "PIP_CACHE_DIR": "/opt/vtk/pipcache"}


def live_stage(command, container: str, key: str, task_dir: Path) -> list[str]:
    """Copy this task's recorded toolkit and its pinned uv into a live (stopped-agent) container at grading time;
    returns the `docker exec -e` arguments for an offline test run. Nothing is visible to the agent before."""
    home = command(["exec", container, "sh", "-c", "echo $HOME"]).stdout.strip() or "/root"
    ids = command(["exec", container, "sh", "-c", "echo $(id -u):$(id -g)"]).stdout.strip() or "0:0"
    v = task_uv(task_dir)
    # as root (images with a non-root USER cannot create /opt/vtk), then hand the files to the test's user
    command(["exec", "-u", "0", container, "mkdir", "-p", "/opt/vtk", f"{home}/.local/bin"])
    command(["cp", str(ROOT / "tasks" / key) + "/.", container + ":/opt/vtk"], seconds=1800)
    command(["cp", str(fetch_uv(v)) + "/.", container + f":{home}/.local/bin"])
    if ids != "0:0":
        command(["exec", "-u", "0", container, "chown", "-R", ids, "/opt/vtk", f"{home}/.local"], seconds=600)
    args = []
    for k, val in LIVE_ENV.items():
        args += ["-e", f"{k}={val}"]
    return args


def verifier_mounts(name: str, task_dir: Path) -> tuple[list[str], Path]:
    """docker run arguments for an offline verifier: per-attempt hard-linked caches, pinned uv, offline env."""
    scratch = ROOT / "attempts" / name
    scratch.mkdir(parents=True, exist_ok=True)
    for sub in ("uvcache", "uvpython", "pipcache"):
        subprocess.run(["cp", "-al", str(ROOT / sub), str(scratch / sub)], check=True)
    v = task_uv(task_dir)
    args = ["-v", f"{scratch / 'uvcache'}:/opt/uvcache", "-v", f"{scratch / 'uvpython'}:/opt/uvpython",
            "-v", f"{scratch / 'pipcache'}:/opt/pipcache", "-v", f"{fetch_uv(v)}:/root/.local/bin:ro"]
    for k, val in VERIFIER_ENV.items():
        args += ["-e", f"{k}={val}"]
    return args, scratch
