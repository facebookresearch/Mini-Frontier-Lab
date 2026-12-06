"""Relative weight change of an actor snapshot against the base model, as the task's weight-change limit defines it:
sqrt(sum ||W - W0||^2) / sqrt(sum ||W0||^2) over all tensors in float64, where model.norm.weight (and lm_head.weight,
which this recipe never changes) are compared after fitting one positive scale.

    python3 weight_change.py base-norm BASE_NORM.json            (once: sum ||W0||^2 over the 16 base shards)
    python3 weight_change.py check BASE_NORM.json ACTOR.safetensors [...]
"""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from data import BASE


def base_norm(out):
    index = json.loads((BASE/"model.safetensors.index.json").read_text())["weight_map"]
    total = 0.0
    count = 0
    for shard in sorted(set(index.values())):
        with safe_open(BASE/shard, framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k).double()
                total += float((t*t).sum())
                count += t.numel()
        print(shard, total, count, flush=True)
    Path(out).write_text(json.dumps({"sum_sq": total, "parameters": count}))


def change(actor, sum_sq):
    index = json.loads((BASE/"model.safetensors.index.json").read_text())["weight_map"]
    handles = {}
    diff = 0.0
    scale = 1.0
    with safe_open(actor, framework="pt", device="cpu") as src:
        for k in src.keys():
            shard = index[k]
            if shard not in handles:
                handles[shard] = safe_open(BASE/shard, framework="pt", device="cpu")
            w0 = handles[shard].get_tensor(k).double()
            w = src.get_tensor(k).double()
            if k == "model.norm.weight":
                scale = float((w*w0).sum()/(w0*w0).sum())   # least-squares positive scale s: W ~ s W0
                w = w/scale
            diff += float(((w-w0)**2).sum())
    return (diff/sum_sq)**0.5, scale


if __name__ == "__main__":
    if sys.argv[1] == "base-norm":
        base_norm(sys.argv[2])
    else:
        sum_sq = json.loads(Path(sys.argv[2]).read_text())["sum_sq"]
        for actor in sys.argv[3:]:
            rel, scale = change(actor, sum_sq)
            print(json.dumps({"actor": actor, "relative_change": rel, "final_norm_scale_fit": scale}), flush=True)
