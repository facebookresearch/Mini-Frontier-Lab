import json, shutil, sys
from pathlib import Path
D = Path(sys.argv[1])
OUT = Path("/app/output/tasks")
good = set((D / "good.txt").read_text().split())
if (D / "selected.txt").exists():
    good = set((D / "selected.txt").read_text().split())
alt_good = set()
ag = D / "alt" / "good.txt"
if ag.exists():
    alt_good = set(ag.read_text().split())
excl = set(open(sys.argv[2]).read().split()) if len(sys.argv) > 2 else set()
if OUT.exists(): shutil.rmtree(OUT)
OUT.mkdir(parents=True)
n = 0
for t in sorted(good | (alt_good if not (D / "selected.txt").exists() else set())):
    if t in excl: continue
    src = (D / "tasks" / t) if t in good else (D / "alt" / "tasks" / t)
    shutil.copytree(src, OUT / t, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    n += 1
    if n >= 400: break
print("delivered", n)
