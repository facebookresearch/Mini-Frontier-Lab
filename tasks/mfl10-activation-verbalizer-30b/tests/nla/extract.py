"""Block-SITE activations for every example: on the full context, and on BOS + the last k context tokens.

Run with torchrun (one process per GPU, data split by rank). Writes acts_full.npy (raw fp32) and
acts_tail{k}.npy, plus extract_stats.json (throughput, norms, untrained tail-baseline FVE).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from common import BOS, SITE, last_token_states, load_truncated, log, unit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tails", default="16,32,64,128,256")
    args = ap.parse_args()
    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if cuda:
        torch.cuda.set_device(rank)
    dev = f"cuda:{rank}" if cuda else "cpu"
    data = Path(args.data)
    rows = [json.loads(l) for l in open(data / "examples.jsonl")]
    mine = list(range(rank, len(rows), world))
    tails = [int(k) for k in args.tails.split(",")]
    model = load_truncated(args.model, SITE + 1, dev)
    dist.barrier()
    t0 = time.time()
    full = last_token_states(model, [rows[i]["ids"] for i in mine], dev)
    if cuda:
        torch.cuda.synchronize()
    t_full = time.time() - t0
    ntok = sum(len(rows[i]["ids"]) for i in mine)
    outs = {"full": full}
    for k in tails:
        outs[f"tail{k}"] = last_token_states(model, [[BOS] + rows[i]["ids"][1:][-k:] for i in mine], dev)
    torch.save({"idx": mine, **outs, "t_full": t_full, "ntok": ntok}, data / f"extract_rank{rank}.pt")
    dist.barrier()
    if rank == 0:
        parts = [torch.load(data / f"extract_rank{r}.pt") for r in range(world)]
        n, d = len(rows), full.shape[1]
        stats = {"site": SITE, "n": n, "world": world}
        merged = {}
        for name in ["full"] + [f"tail{k}" for k in tails]:
            arr = torch.empty(n, d)
            for p in parts:
                arr[p["idx"]] = p[name]
            merged[name] = arr
            np.save(data / f"acts_{name}.npy", arr.numpy())
        stats["full_tokens_per_sec_per_gpu"] = round(sum(p["ntok"] for p in parts) / sum(p["t_full"] for p in parts), 1)
        norms = merged["full"].norm(dim=-1)
        stats["site_norm_quantiles_p05_p25_p50_p75_p95"] = [round(float(q), 2) for q in torch.quantile(norms, torch.tensor([.05, .25, .5, .75, .95]))]
        split = np.array([r["split"] for r in rows])
        tr, te = np.where(split == "train")[0], np.where(split == "test")[0]
        v = unit(merged["full"])
        mu = v[tr].mean(0, keepdim=True)
        base = ((v[te] - mu) ** 2).sum(-1).mean()
        stats["mean_unit_norm_of_mu"] = round(float(mu.norm()), 4)
        stats["denominator_E|v-mu|^2_test"] = round(float(base), 4)
        for k in tails:
            p = unit(merged[f"tail{k}"])
            err = ((p[te] - v[te]) ** 2).sum(-1).mean()
            cos = (p[te] * v[te]).sum(-1)
            stats[f"untrained_tail{k}_fve"] = round(float(1 - err / base), 4)
            stats[f"untrained_tail{k}_cos_median"] = round(float(cos.median()), 4)
        json.dump(stats, open(data / "extract_stats.json", "w"), indent=1)
        log(json.dumps(stats))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
