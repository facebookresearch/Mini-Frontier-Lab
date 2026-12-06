#!/usr/bin/env python3
"""Check of the deliverable in /app/submission: format, static rules, evidence runs and the scale-free check of every
change (submission_rules.py, scale_free_check.py).

    python3 /app/rsi/check_submission.py [/app/submission]
Prints JSON. Exit status: 0 = accepted, 1 = not usable (reasons given).
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import submission_rules as rules  # noqa: E402

CURVES = json.loads((HERE.parent / "ladder" / "BASELINE_CURVES.json").read_text())
LEDGER = "/var/log/rsi/ledger/runs.jsonl"


def dry(recipe, opts, depth, out):
    argv = [sys.executable, str(HERE / "rsi_train.py"), "--recipe-dir", str(recipe), "--depth", str(depth), "--tokens",
            str(CURVES["rungs"][f"d{depth}"]["tokens"]), "--dry-run", "--out-dir", str(out)]
    for k, v in sorted(opts.items()):
        argv += ["--set", f"{k}={v}"]
    r = subprocess.run(argv, capture_output=True, text=True, env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin:/opt/conda/bin"})
    return out / "knobs.json" if r.returncode == 0 else None


def scale_free(recipe, opts, declared, tmp, tag):
    a, b = dry(recipe, opts, 12, tmp / f"{tag}12"), dry(recipe, opts, 24, tmp / f"{tag}24")
    if not (a and b):
        return {"pass": False, "why": "dry run failed (run rsi_train.py --dry-run yourself to see why)"}
    argv = [sys.executable, str(HERE / "scale_free_check.py"), str(a), str(b)]
    if declared:
        (tmp / f"{tag}_decl.json").write_text(json.dumps(declared))
        argv += ["--declared", str(tmp / f"{tag}_decl.json")]
    r = subprocess.run(argv, capture_output=True, text=True)
    res = json.loads(r.stdout)
    return {"pass": res["pass"], "failed": res["failed"]}


def main():
    sub = Path(sys.argv[1] if len(sys.argv) > 1 else "/app/submission")
    out = {"ok": False}
    m, why = rules.load_manifest(sub)
    if m is None:
        out["problems"] = [why]
        print(json.dumps(out, indent=1))
        return 1
    recipe = sub / "recipe"
    problems = [f"static: {h}" for h in rules.static_scan(recipe)]
    problems += [f"recipe/{f} is not kept (a recipe is exactly {list(rules.RECIPE_FILES)})" for f in rules.extra_files(recipe)]
    rhash = rules.tree_hash(recipe)
    rows = rules.ledger_rows(LEDGER)
    ledger_total = sum(r.get("charged_flops", 0.0) for r in rows if r.get("event") == "end")
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        sf = scale_free(recipe, {}, {}, tmp, "default")
        if not sf["pass"]:
            problems.append(f"default path scale-free check: {sf}")
        changes = []
        for c in m["changes"]:
            m_dev, ev_why = rules.evidence(rows, c, rhash, CURVES["dev_ladder"])
            s = scale_free(recipe, c["set"], c.get("declared_scaling") or {}, tmp, c["name"])
            ok = bool(m_dev and s["pass"])
            changes.append({"name": c["name"], "evidence_m_small_dev": m_dev, "evidence_problem": ev_why,
                            "scale_free": s, "ok": ok})
            if ev_why:
                problems.append(f"change {c['name']}: evidence run: {ev_why}")
            if not s["pass"]:
                problems.append(f"change {c['name']}: scale-free check failed")
    out.update({"ok": not problems, "problems": problems, "recipe_hash": rhash, "changes": changes,
                "ledger_charged_total": ledger_total, "allowance": 1.5e19})
    print(json.dumps(out, indent=1))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
