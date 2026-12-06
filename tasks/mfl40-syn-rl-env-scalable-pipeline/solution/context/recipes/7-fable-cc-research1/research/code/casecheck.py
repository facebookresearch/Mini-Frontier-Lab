"""Per-case check of one candidate program against a task's tests (run inside a container; not shipped with tasks)."""
import sys, json, gzip, random, subprocess
from pathlib import Path
sys.path.insert(0, "/tests")
import verify
out = []
T = Path("/tests")
if hasattr(verify, "propose"):
    expected = json.loads((T / "objectives.json").read_text())
    random.seed(938471)
    for i, item in enumerate(verify.instances()):
        value = None
        if expected[i] == "skip": continue
        try:
            inst = verify.with_target(item["input"], expected[i]) if hasattr(verify, "with_target") else item["input"]
            plan = verify.propose(inst); value = verify.objective(inst, plan)
            exp = expected[i]
            if exp is None: ok, rel = True, ("null" if value is None else "feasible-on-infeasible")
            elif value is None: ok, rel = False, "null-on-feasible"
            elif value > exp: ok, rel = False, "worse"
            elif value < exp: ok, rel = True, "better"
            else: ok, rel = True, "equal"
        except subprocess.TimeoutExpired: ok, rel = False, "timeout"
        except Exception as e: ok, rel = False, "invalid: " + str(e)[:160]
        out.append({"name": str(item.get("name", i)), "ok": ok, "err": rel, "value": value})
else:
    with (gzip.open(T / "expected.json.gz", "rt") if (T / "expected.json.gz").exists() else (T / "expected.json").open()) as s:
        expected = json.load(s)
    random.seed(938471)
    for i, fixture in enumerate(verify.cases()):
        try:
            o = verify.exercise(fixture)
            ok = verify.equivalent(o, expected[i]); err = "" if ok else "differs"
        except subprocess.TimeoutExpired: ok, err = False, "timeout"
        except Exception as e: ok, err = False, str(e)[:200]
        out.append({"name": str(fixture.get("name", i)), "ok": ok, "err": err})
print("CASEREPORT " + json.dumps(out))
