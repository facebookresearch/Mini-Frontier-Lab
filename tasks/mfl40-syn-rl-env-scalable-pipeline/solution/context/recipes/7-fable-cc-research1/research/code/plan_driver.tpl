"""Run the installed planner on every graded instance (the generator's instance plus its "target" from
objectives.json), validate each proposed plan with the public contract (/tests/contract.py is a copy of
/work/contract.py) and require a score that is lexicographically <= the instance's target."""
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
TIME_LIMIT = 60

def objective(instance, plan):
    """Score of a proposed plan as a list of ints (None for a null plan); raises on an invalid plan."""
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
                           user=65534, group=65534, extra_groups=(), timeout=TIME_LIMIT,
                           env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "LC_ALL": "C.UTF-8",
                                "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"})
        if p.returncode:
            raise ValueError(f"Planner exited {p.returncode}: {p.stderr.decode(errors='replace')[-1000:]}")
        return json.loads(p.stdout)

def with_target(instance, target):
    """The instance exactly as the planner receives it: the generator's instance plus the top-level key "target"."""
    if not isinstance(instance, dict) or "target" in instance:
        raise ValueError("instance must be an object without a target key")
    return {**instance, "target": target}

def check(instance, target):
    """target is the score of a known feasible plan (a list of ints), or None when the instance has no feasible plan."""
    plan = propose(instance)
    value = objective(instance, plan)
    if target is None:
        # infeasible instance: null is the required answer (a plan that the contract accepts would also be fine)
        return value
    if value is None:
        raise ValueError("Planner printed null for a feasible instance")
    if value > target:
        raise ValueError(f"Score {value!r} is worse than the target {target!r}")
    return value

def main():
    random.seed(938471)
    expected = json.loads((HERE / "objectives.json").read_text())
    count = 0
    for i, item in enumerate(instances()):
        if expected[i] == "skip":
            continue        # instance not used for grading
        try:
            check(with_target(item["input"], expected[i]), expected[i])
        except Exception as exc:
            raise RuntimeError(f"Instance {item.get('name', i)!r}: {exc}") from exc
        count += 1
    if not count:
        raise ValueError("Incomplete scenario set")
    print(f"{count} planner instances passed")

if __name__ == "__main__":
    main()
