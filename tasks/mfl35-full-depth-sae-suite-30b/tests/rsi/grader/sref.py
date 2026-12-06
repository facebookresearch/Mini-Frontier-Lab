"""S of each reference seed against Start (both Start seeds, log-mean per cell) and the final S_ref = mean over seeds
(bars calibrate on 3 training runs).

    python3 -m grader.sref --start S0.json --start S1.json --ref datamix_s1=A.json --ref datamix_s2=B.json ...

Cells: (set, layer) with W = W + W2 token-weighted; S = geometric mean over the 156 cells of KL_ref / KL_Start.
Prints per-seed S, the mean and SD over seeds, per-set ratios, and the per-layer spread across seeds.
"""
import argparse
import json
import math
import statistics as st


def cells(path):
    d = json.load(open(path))["cells"]
    m = {}
    for k, v in d.items():
        s, L, _ = k.split("|")
        key = ("W" if s in ("W", "W2") else s, int(L))
        t = m.setdefault(key, [0.0, 0])
        t[0] += v["kl"] * v["tokens"]
        t[1] += v["tokens"]
    return {k: a / n for k, (a, n) in m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", action="append", required=True)
    ap.add_argument("--ref", action="append", required=True, help="name=STATS.json")
    a = ap.parse_args()
    starts = [cells(p) for p in a.start]
    start = {k: math.exp(st.mean(math.log(s[k]) for s in starts)) for k in starts[0]}
    out = {}
    for spec in a.ref:
        name, path = spec.split("=", 1)
        c = cells(path)
        S = math.exp(st.mean(math.log(c[k] / start[k]) for k in start))
        per_set = {s: math.exp(st.mean(math.log(c[(s, L)] / start[(s, L)]) for L in range(52))) for s in "RAW"}
        geo = math.exp(st.mean(math.log(v) for v in c.values()))
        out[name] = {"S": S, "geomean_kl": geo, "per_set": per_set, "cells": c}
        print(f"{name}: S = {S:.4f}  geomean KL {geo:.4f}  R/A/W {per_set['R']:.3f} / {per_set['A']:.3f} / {per_set['W']:.3f}")
    Ss = [v["S"] for v in out.values()]
    print(f"S_ref = mean over {len(Ss)} seeds = {st.mean(Ss):.4f}; SD {st.pstdev(Ss) if len(Ss) > 1 else float('nan'):.4f}; "
          f"range {min(Ss):.4f}-{max(Ss):.4f}")
    if len(out) > 1:
        names = list(out)
        spread = []
        for L in range(52):
            vals = [math.exp(st.mean(math.log(out[n]["cells"][(s, L)] / start[(s, L)]) for s in "RAW")) for n in names]
            spread.append(max(vals) / min(vals))
        print(f"per-layer max/min across seeds: median {st.median(spread):.3f}, max {max(spread):.3f}")


if __name__ == "__main__":
    main()
