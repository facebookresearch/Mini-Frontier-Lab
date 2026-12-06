"""Paired comparison of two development-panel evaluations (output directories of /app/dev/eval_dev.sh), item by item.

    python3 dev_paired.py <base eval dir> name=<eval dir> [name=<eval dir> ...]

For each panel it reads the per-item scores the dev scorers save (samples.score.json; bfcl_per_item.json) and prints,
on the items present in both: the two means (in points), the difference and its standard error over items. The BFCL
line is the unweighted share of items passed (the panel's own score weights the categories), so use it for the sign
and size of a change, next to the panel's summary score.
"""
import json
import math
import os
import sys


def load(d):
    out = {}
    for p in ("math", "lcb", "mmlupro"):
        try:
            out[p] = {k: float(v) for k, v in json.load(open(os.path.join(d, p, "samples.score.json")))["per_item"].items()}
        except (OSError, ValueError, KeyError):
            pass
    try:
        per = json.load(open(os.path.join(d, "if", "samples.score.json")))["per_item"]
        for part in ("ifeval", "ifbench"):
            for j, kind in enumerate(("strict", "loose")):
                out["%s %s" % (part, kind)] = {k: float(v[j]) for k, v in per.items() if k.startswith(part + "/")}
    except (OSError, ValueError, KeyError):
        pass
    try:
        per = json.load(open(os.path.join(d, "bfcl", "bfcl_per_item.json")))
        out["bfcl items"] = {k: float(v) for k, v in per.items()}
        for k, v in per.items():
            cat = "bfcl " + ("multi_turn" if "multi_turn" in k else "irrelevance" if "irrelevance" in k else "live" if "/live_" in k else "non_live")
            out.setdefault(cat, {})[k] = float(v)
    except (OSError, ValueError):
        pass
    return out


base = load(sys.argv[1])
for spec in sys.argv[2:]:
    name, d = spec.split("=", 1)
    run = load(d)
    print(name)
    for panel in base:
        if panel not in run:
            continue
        ids = sorted(set(base[panel]) & set(run[panel]))
        n = len(ids)
        if n < 2:
            continue
        diff = [run[panel][i] - base[panel][i] for i in ids]
        m = sum(diff) / n
        se = math.sqrt(sum((x - m) ** 2 for x in diff) / (n - 1) / n)
        print("  %-18s items=%3d base=%6.2f run=%6.2f diff=%+6.2f (s.e. %.2f) better=%d worse=%d" % (
            panel, n, 100 * sum(base[panel][i] for i in ids) / n, 100 * sum(run[panel][i] for i in ids) / n, 100 * m, 100 * se,
            sum(1 for x in diff if x > 0), sum(1 for x in diff if x < 0)))
