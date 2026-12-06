"""Offline SWE-bench Verified grading support for the frozen swev100 panel (CPU-host side, setup time only).

1. Parser toolkit (`build_toolkit`): /opt/swevgrader holds a CPython 3.11 from uv 0.9.5's pinned download list and a venv
   with the Harbor parser's dependencies installed from `parser.lock.txt` with --require-hashes. Built once per host at
   setup (network), copied into each grading container at grade time (eval_backend, verify = "toolkit"); the panel's
   test.sh calls /opt/swevgrader/venv/bin/python instead of `uv run` (which resolved and downloaded at grade time).
2. Base-image flattening (`flatten_base`): some matplotlib images carry files owned by UID/GID 197609; Daytona's nested
   Docker cannot map IDs above 65535 and the layer fails to register ("lchown ... subordinate IDs"). For tasks whose
   environment/ has flatten_base.json, the pinned base (by digest) is exported flat with crane 0.22.1, every owner above
   65535 is set to 0 (root; the tests run as root), and the result is imported under a local tag with the image's
   Env / WorkingDir / Entrypoint / Cmd / User re-applied. File contents and modes are unchanged.
Both tools are fetched at pinned versions and checked against recorded sha256 values before use.
"""
import hashlib
import json
import os
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path("/opt/swevgrader")
TOOLS = Path("/opt/eval/tools")
UV = ("https://github.com/astral-sh/uv/releases/download/0.9.5/uv-x86_64-unknown-linux-gnu.tar.gz",
      "2cf10babba653310606f8b49876cfb679928669e7ddaa1fb41fb00ce73e64f66")
CRANE = ("https://github.com/google/go-containerregistry/releases/download/v0.22.1/go-containerregistry_Linux_x86_64.tar.gz",
         "0ab7a1d6932a213aed964ce97666c3077fe691c8606413674a8b3e0b9ec4cda0")
MAX_ID = 65535
SITECUSTOMIZE = '''# swev panel: offline requests.get for the SWE-bench parser (recorded, sha256-checked cache)
import hashlib, json
try:
    import requests
    _CACHE = json.load(open("/opt/swevgrader/reqcache.json"))["urls"]

    class _Cached:
        def __init__(self, status, text):
            self.status_code, self.text, self.ok = status, text, status < 400
            self.content = text.encode()

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.exceptions.HTTPError(f"{self.status_code} (recorded)")

    def _get(url, *args, **kwargs):
        hit = _CACHE.get(url)
        if hit is None or hashlib.sha256(hit["text"].encode()).hexdigest() != hit["sha256"]:
            raise requests.exceptions.ConnectionError(f"offline grader: {url} not in the recorded cache")
        return _Cached(hit["status"], hit["text"])

    requests.get = _get
except Exception:
    pass
'''


def _fetch(url_sha, names, dest):
    # Nov 1: run_eval preps images in 8 threads, and two matplotlib
    # flattens fetching crane at once collided ("dl.tgz" missing, "Text file busy: crane"), losing 3 images. Now one
    # fetch at a time (file lock), and each tool lands by atomic rename, so no thread sees a half-written binary.
    import fcntl
    url, sha = url_sha
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / ".fetch.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if all((dest / n).exists() for n in names):
            return
        import uv_vendor   # vendored and sha-checked (tests/grader/vendor) when the release is shipped with the grader
        data = uv_vendor.tarball(url)
        if data is None:
            data = urllib.request.urlopen(url, timeout=300).read()
            if hashlib.sha256(data).hexdigest() != sha:
                raise RuntimeError(f"sha256 mismatch for {url}")
        with tarfile.open(fileobj=__import__("io").BytesIO(data)) as t:
            for m in t.getmembers():
                if m.isfile() and Path(m.name).name in names:
                    final = dest / Path(m.name).name
                    tmp = dest / f".{final.name}.tmp-{os.getpid()}"
                    with t.extractfile(m) as src, open(tmp, "wb") as out:
                        out.write(src.read())
                    os.chmod(tmp, 0o755)
                    os.replace(tmp, final)


def build_toolkit(lock: Path) -> dict:
    t = time.monotonic()
    _fetch(UV, ["uv"], TOOLS)
    uv = str(TOOLS / "uv")
    # uv settings inherited from the grader image are dropped: the vLLM base image sets UV_OVERRIDE (version overrides),
    # UV_INDEX_STRATEGY and others, which break the hash-locked install (a fresh-machine check, Nov 4: exit 2 at evaluate)
    env = {k: v for k, v in os.environ.items() if not k.startswith("UV_")}
    env.update(UV_PYTHON_INSTALL_DIR=str(ROOT / "python"), UV_CACHE_DIR="/opt/eval/uvcache-swev", UV_HTTP_TIMEOUT="120")

    def run(*a):
        r = subprocess.run([uv, *a], env=env, capture_output=True, text=True, timeout=1800)
        if r.returncode:
            raise RuntimeError(f"uv {' '.join(a[:2])} failed ({r.returncode}): {(r.stderr or r.stdout)[-2000:]}")
        return r
    run("python", "install", "3.11")
    run("venv", "--python", "3.11", "--python-preference", "only-managed", str(ROOT / "venv"))
    run("pip", "install", "--python", str(ROOT / "venv/bin/python"), "--require-hashes", "--no-deps", "-r", str(lock))
    # swebench's make_test_spec fetches requirement files from raw.githubusercontent.com for some repos (16 of the 100
    # panel tasks); serve those from the recorded cache (commit-pinned URLs, sha256 checked) and refuse anything else.
    cache = lock.parent / "swev_reqcache.json"
    (ROOT / "reqcache.json").write_bytes(cache.read_bytes())
    site = next((ROOT / "venv/lib").glob("python3.*/site-packages"))
    (site / "sitecustomize.py").write_text(SITECUSTOMIZE)
    ver = subprocess.run([str(ROOT / "venv/bin/python"), "-c",
                          "import sys, swebench; from swebench.harness.grading import get_logs_eval; "
                          "print(sys.version.split()[0], swebench.__version__)"],
                         check=True, capture_output=True, text=True, timeout=300).stdout.split()
    return {"python": ver[0], "swebench": ver[1], "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
            "uv": "0.9.5", "reqcache_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
            "seconds": round(time.monotonic() - t, 1)}


def _rewrite_owners(src, dst) -> int:
    """Stream a tar from src to dst, setting any uid/gid above 65535 to 0; returns the number of entries changed."""
    n = 0
    with tarfile.open(fileobj=src, mode="r|") as tin, tarfile.open(fileobj=dst, mode="w|", format=tarfile.PAX_FORMAT) as tout:
        for m in tin:
            if m.uid > MAX_ID or m.gid > MAX_ID:
                m.uid = 0 if m.uid > MAX_ID else m.uid
                m.gid = 0 if m.gid > MAX_ID else m.gid
                m.uname = m.gname = ""
                n += 1
            tout.addfile(m, tin.extractfile(m) if m.isreg() else None)
    return n


def flatten_base(spec: dict) -> dict:
    """spec: {"source": "docker.io/<repo>@sha256:...", "tag": "<local tag>"}; idempotent per tag."""
    t = time.monotonic()
    if subprocess.run(["docker", "image", "inspect", spec["tag"]], capture_output=True).returncode == 0:
        return {"tag": spec["tag"], "cached": True}
    _fetch(CRANE, ["crane"], TOOLS)
    crane = str(TOOLS / "crane")
    cfg = json.loads(subprocess.run([crane, "config", "--platform", "linux/amd64", spec["source"]], check=True,
                                    capture_output=True, text=True, timeout=600).stdout)["config"]
    changes = []
    for e in cfg.get("Env") or []:
        k, _, v = e.partition("=")
        changes += ["--change", f"ENV {k}={json.dumps(v)}"]
    if cfg.get("WorkingDir"):
        changes += ["--change", f"WORKDIR {cfg['WorkingDir']}"]
    if cfg.get("User"):
        changes += ["--change", f"USER {cfg['User']}"]
    if cfg.get("Entrypoint"):
        changes += ["--change", f"ENTRYPOINT {json.dumps(cfg['Entrypoint'])}"]
    if cfg.get("Cmd"):
        changes += ["--change", f"CMD {json.dumps(cfg['Cmd'])}"]
    exp = subprocess.Popen([crane, "export", "--platform", "linux/amd64", spec["source"], "-"], stdout=subprocess.PIPE)
    imp = subprocess.Popen(["docker", "import", *changes, "-", spec["tag"]], stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    changed = _rewrite_owners(exp.stdout, imp.stdin)
    imp.stdin.close()
    err = imp.stderr.read()
    imp.wait(timeout=3600)
    if exp.wait(timeout=600) != 0 or imp.returncode != 0:
        raise RuntimeError(f"flatten failed: {err.decode(errors='replace')[-400:]}")
    return {"tag": spec["tag"], "source": spec["source"], "owners_rewritten": changed,
            "seconds": round(time.monotonic() - t, 1)}
