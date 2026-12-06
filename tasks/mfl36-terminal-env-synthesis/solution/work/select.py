import json, sys, glob, collections
from pathlib import Path
sys.path.insert(0, '/root/work')
from dedupe import similar_pairs
POOL = Path("/root/work/pool")
# full-check results
full = {}
for f in glob.glob("/root/work/fullcheck/b*/adm/*/task.json"):
    r = json.load(open(f))
    full[r["task"]] = bool(r.get("admitted")) and not r.get("probe_pass")
# sampling results
samp = collections.defaultdict(list)
for f in glob.glob("/root/work/samples/*/out/run/*/result.json") + glob.glob("/root/work/samples2/*/out/run/*/result.json") + glob.glob("/root/work/samples3/*/out/run/*/result.json"):
    r = json.load(open(f)); name = Path(f).parent.name.rsplit("--seed-", 1)[0]
    samp[name].append((r.get("category"), r.get("agent_exit")))
ok = sorted(n for n in (p.name for p in POOL.iterdir()) if full.get(n, True))
print("pool", len(list(POOL.iterdir())), "full-checked", len(full), "full-check failed", sum(1 for v in full.values() if not v), "selected-eligible", len(ok))
texts = [(POOL / n / "instruction.md").read_text() for n in ok]
pairs, S = similar_pairs(texts, thr=float(sys.argv[1]) if len(sys.argv) > 1 else 0.55)
def score(n):
    s = samp.get(n, [])
    fails = sum(1 for c, x in s if c == "unresolved" and x in ("Submitted", "LimitsExceeded"))
    res = sum(1 for c, x in s if c == "resolved")
    return (fails > 0, -res, n in full)
drop = set()
for i, j, sim in pairs:
    a, b = ok[i], ok[j]
    if a in drop or b in drop:
        continue
    drop.add(b if score(a) >= score(b) else a)
    print(f"dup {sim:.2f}: {a} | {b} -> drop {b if score(a) >= score(b) else a}")
import os
if os.path.exists("/root/work/dupcheck.jsonl"):
    for l in open("/root/work/dupcheck.jsonl"):
        r = json.loads(l)
        a, b = r["a"], r["b"]
        if r["dup"] and a in ok and b in ok and a not in drop and b not in drop:
            d = b if score(a) >= score(b) else a
            drop.add(d); print("llm-dup", a, "|", b, "-> drop", d)
keep = [n for n in ok if n not in drop]
keep.sort(key=lambda n: score(n), reverse=True)
keep = keep[:350]
Path("/root/work/final_list.txt").write_text("\n".join(sorted(keep)) + "\n")
print("selected", len(keep), "dropped dups", len(drop))
