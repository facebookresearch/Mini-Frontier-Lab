#!/usr/bin/env python3
"""Layer -> GPU/group assignment for the final finetune: balance the per-step cost over the 8 GPUs (greedy), then split
each GPU's layers (sorted) into groups: 2 dictionaries in the groups with early layers (longest downstream graphs),
3 allowed in a last group of late layers.
usage: plan_final.py MAXG [MIN_LAYER=0]"""
import sys
maxg = int(sys.argv[1]) if len(sys.argv) > 1 else 4
lo = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ngpu = 8
layers = list(range(lo, 52)); cap = -(-len(layers) // ngpu)
cost = lambda L: (51 - L) + 8.0
load = [0.0] * ngpu; lay = [[] for _ in range(ngpu)]
for L in sorted(layers, key=cost, reverse=True):
    cands = [g for g in range(ngpu) if len(lay[g]) < cap]
    g = min(cands, key=lambda g: (load[g], g)); lay[g].append(L); load[g] += cost(L)
for g in range(ngpu):
    ls = sorted(lay[g]); n = len(ls)
    if maxg >= 4:
        ng = -(-n // maxg); sizes = [n // ng + (1 if i < n % ng else 0) for i in range(ng)]
    else:
        sizes = {4: [2, 2], 5: [2, 3], 6: [2, 2, 2], 7: [2, 2, 3]}[n]
    groups = []; i = 0
    for sz in sizes:
        groups.append(ls[i:i + sz]); i += sz
    print(g, ';'.join(','.join(str(x) for x in gr) for gr in groups), round(sum(cost(L) for L in ls) + 14 * len(groups), 1))
