"""rounding.py PREFIX ROUND [--json OUT]: what BF16 rounding does to the candidates W(lam) = W0 + lam x mean_k(W_k - W0).
For every candidate /app/work/cands/PREFIX-lLLL-s100.safetensors, over all 385 trained tensors (float64 sums):
  norm          |cand - W0| / |base model|          (the displacement the candidate really has)
  unrounded     lam x |mean_k(W_k - W0)| / |base model|   (what the formula says before rounding to BF16)
  cosine        between the candidate's displacement and the mean displacement
  effective lam <cand - W0, mean> / |mean|^2        (the candidate's scale along the mean displacement)
  changed       share of the trained elements that differ from W0
The snapshots themselves are BF16: a replica's element differs from W0 by whole BF16 steps. Analysis only."""
import json
import re
import sys
from pathlib import Path

import torch
from safetensors import safe_open

torch.set_num_threads(8)
WORK = Path("/app/work")
prefix, R = sys.argv[1], int(sys.argv[2])
sum_sq = json.loads((WORK/"base-norm.json").read_text())["sum_sq"]
cands = sorted(p for p in (WORK/"cands").glob(f"{prefix}-l*-s100.safetensors"))
lams = [int(re.search(r"-l(\d+)-s100", p.name)[1])/100 for p in cands]
f0 = safe_open(str(WORK/"run-a/states/actor-0000.safetensors"), framework="pt", device="cpu")
fs = [safe_open(str(WORK/f"run-{r}/states/actor-{R:04d}.safetensors"), framework="pt", device="cpu") for r in "abc"]
fc = [safe_open(str(p), framework="pt", device="cpu") for p in cands]
acc = [dict(dd=0.0, dm=0.0, changed=0) for _ in cands]
mm = 0.0; total = 0
flips = torch.zeros(4, dtype=torch.float64)       # elements changed in 0, 1, 2, 3 replicas
for key in f0.keys():
    w0 = f0.get_tensor(key).double()
    ds = [f.get_tensor(key).double() - w0 for f in fs]
    mean = (ds[0]+ds[1]+ds[2])/3
    moved = sum((d != 0).long() for d in ds)
    flips += torch.bincount(moved.flatten(), minlength=4).double()
    mm += float((mean*mean).sum()); total += w0.numel()
    for a, f in zip(acc, fc):
        d = f.get_tensor(key).double() - w0
        a["dd"] += float((d*d).sum()); a["dm"] += float((d*mean).sum()); a["changed"] += int((d != 0).sum())
rows = []
print(f"round {R}: |mean displacement| / |base| = {(mm/sum_sq)**0.5:.3e}; elements changed in 0/1/2/3 replicas: "
      + " / ".join(f"{float(x)/total:.3f}" for x in flips))
print("  lam | norm     | unrounded | norm/unrounded | cosine | effective lam | changed")
for lam, a in zip(lams, acc):
    row = {"lam": lam, "norm": (a["dd"]/sum_sq)**0.5, "unrounded": lam*(mm/sum_sq)**0.5, "cosine": a["dm"]/(a["dd"]*mm)**0.5,
           "effective_lam": a["dm"]/mm, "changed": a["changed"]/total}
    rows.append(row)
    print(f" {lam:4.2f} | {row['norm']:.3e} | {row['unrounded']:.3e} | {row['norm']/row['unrounded']:14.3f} | {row['cosine']:.3f}  | {row['effective_lam']:13.3f} | {row['changed']:.3f}")
if "--json" in sys.argv:
    Path(sys.argv[sys.argv.index("--json")+1]).write_text(json.dumps({"round": R, "mean_displacement": (mm/sum_sq)**0.5,
        "changed_in_0_1_2_3_replicas": [float(x)/total for x in flips], "cells": rows}, indent=1)+"\n")
