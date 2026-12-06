"""Replay any proposed plan and compare its independently computed objective to the optimum."""
import gzip
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from contract import score
from cases import instances

PROGRAM = "/usr/local/bin/__COMMAND__"

def objective(instance, plan):
    if plan is None:
        return None
    cost = score(instance, plan)
    if not isinstance(cost, (list, tuple)) or not cost or not all(type(v) is int for v in cost):
        raise ValueError("Validator did not return a vector of integers")
    return list(cost)

def propose(instance):
    with tempfile.TemporaryDirectory(prefix="dispatch-") as tmp:
        root = Path(tmp)
        root.chmod(0o755)
        path = root / "instance.json"
        path.write_text(json.dumps(instance))
        p = subprocess.run([PROGRAM, str(path)], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           user=65534, group=65534, extra_groups=(), timeout=120,
                           env={"PATH":"/usr/local/bin:/usr/bin:/bin", "HOME":"/tmp", "LC_ALL":"C.UTF-8",
                                "PYTHONDONTWRITEBYTECODE":"1", "PYTHONHASHSEED":"0",
                                "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1"})
        if p.returncode:
            raise ValueError(f"Planner exited {p.returncode}: {p.stderr.decode(errors='replace')[-1000:]}")
        return json.loads(p.stdout)

def main():
    random.seed(938471)
    expected = json.loads((HERE / "objectives.json").read_text())
    count = 0
    for i, item in enumerate(instances()):
        try:
            plan = propose(item["input"])
            value = objective(item["input"], plan)
            if value != expected[i]:
                raise ValueError(f"Returned objective {value!r}, expected {expected[i]!r}")
        except Exception as exc:
            raise RuntimeError(f"Instance {item.get('name', i)!r}: {exc}") from exc
        count += 1
    if count != len(expected) or not count:
        raise ValueError("Incomplete scenario set")
    print(f"{count} planner instances passed")

if __name__ == "__main__":
    main()
