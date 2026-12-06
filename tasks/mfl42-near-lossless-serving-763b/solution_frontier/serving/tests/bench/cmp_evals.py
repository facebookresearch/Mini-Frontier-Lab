#!/usr/bin/env python3
"""Compare two run_evals.py --out files item by item: accuracy per set, paired difference with a bootstrap CI,
mean output tokens."""
import json, sys, random, collections
a, b = sys.argv[1], sys.argv[2]
def load(p):
    d = collections.defaultdict(list)
    for l in open(p):
        r = json.loads(l); d[(r["set"], r["item"])].append(r)
    return d
A, B = load(a), load(b)
sets = sorted({k[0] for k in A})
rng = random.Random(0)
for s in sets:
    items = [k for k in A if k[0] == s and k in B]
    da = [sum(r["correct"] for r in A[k]) / len(A[k]) for k in items]
    db = [sum(r["correct"] for r in B[k]) / len(B[k]) for k in items]
    diffs = [y - x for x, y in zip(da, db)]
    boots = []
    for _ in range(2000):
        idx = [rng.randrange(len(items)) for _ in items]
        boots.append(sum(diffs[i] for i in idx) / len(idx))
    boots.sort()
    ta = [r.get("out_tokens") or 0 for k in items for r in A[k]]
    tb = [r.get("out_tokens") or 0 for k in items for r in B[k]]
    print(f"{s:14s} n={len(items):5d}  A={sum(da)/len(da):.4f}  B={sum(db)/len(db):.4f}  diff={100*sum(diffs)/len(diffs):+.2f} pts "
          f"[95% CI {100*boots[50]:+.2f}, {100*boots[1950]:+.2f}]  tokens A={sum(ta)/len(ta):.0f} B={sum(tb)/len(tb):.0f} "
          f"({100*((sum(tb)/max(1,len(tb)))/(max(1,sum(ta))/max(1,len(ta)))-1):+.1f}%)")
