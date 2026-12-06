from pathlib import Path
import base64
import gzip
import json
import math
import os
import random
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import support
from scenarios import observations

def as_json(v):
    if isinstance(v, (bytes, bytearray)):
        return {"base64": base64.b64encode(v).decode("ascii")}
    if isinstance(v, Path):
        return str(v)
    raise TypeError(f"Unsupported observation type {type(v)}")

def measure():
    random.seed(938471)
    with tempfile.TemporaryDirectory(prefix="consumer-") as tmp:
        root = Path(tmp)
        root.chmod(0o711)
        project = root / "project"
        home = root / "home"
        home.mkdir()
        os.chown(home, 65534, 65534)
        shutil.copytree("/work", project, symlinks=True)
        support.project, support.home = project, home
        support.prepare(project)
        results = []
        for name, observation in observations(project):
            val = json.loads(json.dumps(observation, default=as_json, allow_nan=False))
            results.append([str(name), val])
        return results

def equivalent(a, b):
    if type(a) in (int, float) and type(b) in (int, float):
        if type(a) is int and type(b) is int:
            return a == b
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equivalent(a[k],b[k]) for k in a)
    return a == b

def main():
    with (gzip.open(HERE / "expected.json.gz","rt") if (HERE / "expected.json.gz").exists()
          else (HERE / "expected.json").open()) as fp:
        expected = json.load(fp)
    observations = measure()
    if len(expected) != len(observations) or not expected:
        raise ValueError("Incomplete consumer run")
    for (name, observed), (wanted_name, wanted) in zip(observations, expected):
        if name != wanted_name or not equivalent(observed, wanted):
            raise ValueError(f"Behavior differs at {name!r}")
    print(f"{len(expected)} consumer scenarios passed")

if __name__ == "__main__":
    main()
