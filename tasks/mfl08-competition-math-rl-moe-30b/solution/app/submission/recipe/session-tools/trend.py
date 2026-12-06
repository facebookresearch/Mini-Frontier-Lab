"""On-policy trend by block of rounds, from the rollout records of the three replicas: accuracy (reference scorer),
share of replies cut at the training cap, mean reply tokens.
    python3 tools/trend.py [BLOCK] [--md]"""
import json
import sys
from pathlib import Path

args = [a for a in sys.argv[1:] if a != "--md"]
block = int(args[0]) if args else 8
md = "--md" in sys.argv
stats = {}
for tag in "abc":
    root = Path(f"/app/work/run-{tag}")
    for line in (root/"rounds.jsonl").read_text().splitlines():
        rd = json.loads(line)["round"]
        f = root/"rollouts"/f"rl-{rd:04d}.json"
        if f.is_file():
            d = json.loads(f.read_text())
            stats[tag, rd] = (d["completions"], d["strict_correct"], d["completions"]-d["stopped"], d["tokens"])
last = min(max(r for t, r in stats if t == tag) for tag in "abc")
if md:
    print("| rounds | a | b | c |"); print("|---|---|---|---|")
for lo in range(1, last+1, block):
    hi = min(lo+block-1, last)
    cells = []
    for tag in "abc":
        sel = [stats[tag, r] for r in range(lo, hi+1) if (tag, r) in stats]
        n = sum(x[0] for x in sel)
        cells.append(f"{sum(x[1] for x in sel)/n:.3f} / {sum(x[2] for x in sel)/n:.3f} / {sum(x[3] for x in sel)/n:,.0f}")
    print((f"| {lo}-{hi} | " + " | ".join(cells) + " |") if md else f"{lo:4d}-{hi:<4d} " + "   ".join(cells))
