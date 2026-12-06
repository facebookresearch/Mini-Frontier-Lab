"""Materialise the graded fixture cases of a candidate as data (tests/cases.json[.gz]) with a tiny loader tests/cases.py,
so that cases withheld from grading are no longer part of the task."""
import gzip, json, shutil, subprocess
from pathlib import Path
ROOT = Path('/tmp/forge')
GEN = r'''
import sys, json, base64, random
sys.path.insert(0, "/tests")
from cases import cases
random.seed(938471)
def enc(v):
    if isinstance(v, (bytes, bytearray, memoryview)): return {"__bytes_b64__": base64.b64encode(bytes(v)).decode()}
    if isinstance(v, dict):
        if not all(isinstance(k, str) for k in v): raise TypeError("non-string key")
        if "__bytes_b64__" in v: raise TypeError("reserved key")
        return {k: enc(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [enc(x) for x in v]
    if v is None or isinstance(v, (str, bool, int)): return v
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")): raise TypeError("non-finite float")
        return v
    raise TypeError("unsupported " + type(v).__name__)
sys.stdout.write(json.dumps([enc(c) for c in cases()], ensure_ascii=True))
'''
LOADER = '''"""Fixture cases of the black-box check, stored as data next to this file (cases.json or cases.json.gz).

Every case lists the files to create in a fresh directory, the invocations to run and the observable results to
collect; binary payloads are stored as {"__bytes_b64__": "<base64>"}.  The expected observable results are in
expected.json (or expected.json.gz), in the same order."""
import base64
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _decode(value):
    if isinstance(value, dict):
        if set(value) == {"__bytes_b64__"}:
            return base64.b64decode(value["__bytes_b64__"])
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item) for item in value]
    return value


def cases():
    plain = HERE / "cases.json"
    if plain.exists():
        data = json.loads(plain.read_text(encoding="utf-8"))
    else:
        data = json.loads(gzip.decompress((HERE / "cases.json.gz").read_bytes()).decode("utf-8"))
    for case in data:
        yield _decode(case)
'''


def materialise(task, keep, n):
    """Replace tests/cases.py by a data file holding exactly the graded cases (positions `keep` of the current cases(),
    or all of them when keep is None).  Raises on failure and then leaves the directory untouched."""
    tests = task / "tests"
    r = subprocess.run(["docker", "run", "--rm", "--network", "none", "-v", f"{tests}:/tests:ro", "python:3.12-slim-bookworm",
                        "python3", "-c", GEN], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
    if r.returncode:
        raise RuntimeError("generator dump failed: " + r.stderr.decode(errors="replace")[-300:])
    data = json.loads(r.stdout)
    if n is not None and len(data) != n:
        raise RuntimeError(f"generator yields {len(data)} cases, coverage has {n}")
    if keep is not None:
        data = [data[i] for i in keep]
    if not all(isinstance(c, dict) for c in data):
        raise RuntimeError("case is not an object")
    bak = ROOT / "history" / f"{task.name}.tests_pre_mat"
    if not bak.exists():
        shutil.copytree(tests, bak)
    pretty = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    for old in ("cases.json", "cases.json.gz"):
        if (tests / old).exists():
            (tests / old).unlink()
    if len(pretty.encode()) <= 60000:
        (tests / "cases.json").write_text(pretty, encoding="utf-8")
    else:
        (tests / "cases.json.gz").write_bytes(gzip.compress(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode(), mtime=0))
    (tests / "cases.py").write_text(LOADER)
    for junk in tests.glob("__pycache__"):
        shutil.rmtree(junk, ignore_errors=True)
    return True
