import json, shutil, sys
from pathlib import Path
D = Path(sys.argv[1])
G = Path("/app/gen")
srcs = json.load(open(str(D / "tasks") + ".sources.json"))
good = set((D / "good.txt").read_text().split())
bad = [t for t in srcs if t not in good]
alt_dir = D / "alt" / "tasks"
if alt_dir.exists(): shutil.rmtree(alt_dir)
alt_dir.mkdir(parents=True)
order = ["hardened_qr", "final", "work"]
picked = {}
for t in bad:
    cur = Path(srcs[t][0]).parent.name
    cands = [G / o / t for o in order if o != cur and (G / o / t / "instruction.md").exists()]
    # do not go back to a version that is the same as the failing one
    for c in cands:
        if c.parent.name == "hardened_qr" and cur in ("final", "work"):
            continue
        if cur == "work":
            break
        shutil.copytree(c, alt_dir / t, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        picked[t] = str(c)
        break
json.dump(picked, open(D / "alt" / "picked.json", "w"), indent=1)
print("bad", len(bad), "alternatives", len(picked), picked)
