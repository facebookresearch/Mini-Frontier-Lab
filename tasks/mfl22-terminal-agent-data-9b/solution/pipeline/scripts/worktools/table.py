#!/usr/bin/env python3
"""Work tool: resolved counts per student and round, and the counts the decision rule uses (common attempts)."""
import sys, os
sys.path.insert(0, "/app/submission/recipe/scripts")
import eval_report as er
E = "/app/work/exp"
names = ["Bp", "A", "C"]
R = {}
for n in names:
    R[n] = {1: er.load(f"{E}/{n}/dev"), 2: er.load(f"{E}/{n}/dev2") if os.path.isdir(f"{E}/{n}/dev2") else []}
for rnd in (1, 2):
    print(f"round {rnd}:")
    for n in names:
        rows = R[n][rnd]
        print(f"   {n:3s} resolved {sum(r['resolved'] for r in rows):3d} of {len(rows):3d} finished")
    common = set.intersection(*[{(r["task"], r["seed"]) for r in R[n][rnd]} for n in names])
    print(f"   attempts finished for all three: {len(common)}; resolved on those: " +
          ", ".join(f"{n} {sum(r['resolved'] for r in R[n][rnd] if (r['task'], r['seed']) in common)}" for n in names))
allr = {n: R[n][1] + R[n][2] for n in names}
common = set.intersection(*[{(r["task"], r["seed"]) for r in allr[n]} for n in names])
print(f"both rounds: attempts finished for all three: {len(common)}; resolved on those: " +
      ", ".join(f"{n} {sum(r['resolved'] for r in allr[n] if (r['task'], r['seed']) in common)}" for n in names))
if os.path.isdir(f"{E}/base/dev"):
    b = er.load(f"{E}/base/dev")
    print(f"untrained student: resolved {sum(r['resolved'] for r in b)} of {len(b)} finished")
    cb = {(r["task"], r["seed"]) for r in b}
    for n in names:
        rows = [r for r in R[n][1] if (r["task"], r["seed"]) in cb]
        print(f"   {n} on the untrained student's attempts (seeds 1-3): {sum(r['resolved'] for r in rows)} of {len(rows)}")
