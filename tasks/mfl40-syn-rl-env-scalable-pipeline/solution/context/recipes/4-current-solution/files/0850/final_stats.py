import json, os, glob, hashlib, collections
from pathlib import Path
OUT = Path("/app/output/tasks"); W = Path("/app/work")
names = sorted(p.name for p in OUT.iterdir() if p.is_dir())
xl = set(json.loads(l)["slug"] for l in open(W / "listXL.jsonl"))
base = collections.Counter(); hard = 0; nxl = 0; boosted = 0
for n in names:
    df = (OUT / n / "environment/Dockerfile").read_text()
    for line in df.splitlines():
        if line.startswith("FROM"): base[line.split()[1]] += 1; break
    hj = W / "cands" / n / "harden.json"
    try:
        if json.loads(hj.read_text()).get("ok"): hard += 1
    except Exception: pass
    if n in xl: nxl += 1
    try:
        if json.loads((W / "cands" / n / "boost.json").read_text()).get("ok"): boosted += 1
    except Exception: pass
jd = collections.Counter(); crit = collections.Counter()
for n in names:
    d = OUT / n
    try:
        h = hashlib.sha1((d / "instruction.md").read_bytes() + (d / "tests/test_outputs.py").read_bytes()).hexdigest()
        j = json.loads((W / "judge" / f"{n}.json").read_text())
    except Exception:
        jd["not_judged"] += 1; continue
    v = j.get("verdict")
    if not v: jd["no_verdict"] += 1; continue
    cur = "current" if j.get("hash") == h else "stale"
    bad = [k for k in ("C1","C2","C3","C4","C5","C6","C7") if v.get(k) is False]
    jd[(cur, "all_ok" if not bad else "flagged")] += 1
    if cur == "current":
        for k in bad: crit[k] += 1
try: dl = json.loads((W / "delivered.json").read_text())
except Exception: dl = {}
print(json.dumps({"delivered": len(names), "base_images": dict(base), "hardened": hard, "xl_wave": nxl, "via_booster": boosted,
                  "judge_proxy": {str(k): v for k, v in jd.items()}, "judge_flag_criteria": dict(crit),
                  "recheck_pass": len(names) - len(dl.get("unchecked", [])), "recheck_unchecked": len(dl.get("unchecked", [])), "left_out": dl.get("left_out")}, indent=1))
