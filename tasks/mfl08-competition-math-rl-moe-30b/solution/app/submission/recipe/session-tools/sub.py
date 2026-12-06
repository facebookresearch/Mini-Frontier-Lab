"""sub.py PRIO PANEL N CAND.safetensors [CAND ...] [--reps R] [--temp T] [--top-p P] [--length L] [--template default]
Queue evaluation-only panels on the shared pool (grader decoding by default: T=1.0, top_p=0.7, 20,480-token cap).
Every repetition is its own job (its own engine draw); results land in /app/work/pool/eval."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, "/app/work/recipe")
from jobs import submit
from panel import job

ROOT = Path("/app/work/pool")
ap = argparse.ArgumentParser()
ap.add_argument("prio", type=int)
ap.add_argument("panel", choices=["aime24", "dev"])
ap.add_argument("n", type=int)
ap.add_argument("cands", type=Path, nargs="+")
ap.add_argument("--reps", type=int, default=1)
ap.add_argument("--first-rep", type=int, default=0)
ap.add_argument("--temp", type=float, default=1.0)
ap.add_argument("--top-p", type=float, default=0.7)
ap.add_argument("--length", type=int, default=20480)
ap.add_argument("--template", default="default")
a = ap.parse_args()
for c in a.cands:
    c = c.absolute()
    assert c.is_file(), c
    for rep in range(a.first_rep, a.first_rep+a.reps):
        jb = job(ROOT, a.panel, 0, a.temp, a.top_p, a.n, a.length, a.template, 1000+rep, c)
        jb["name"] = f"eval-p{a.prio}-" + jb["name"][len("eval-"):]
        if (ROOT/"eval"/(jb["name"]+".json")).exists() or any((ROOT/"queue").glob(jb["name"]+".*")):
            print("exists", jb["name"]); continue
        submit(ROOT, jb)
        print("queued", jb["name"])
