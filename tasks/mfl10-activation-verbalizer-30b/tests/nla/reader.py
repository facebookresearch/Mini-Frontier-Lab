"""Grader-trained readers (torchrun, one process per GPU; base model loaded once, arms trained in sequence).

Reader input: BOS + "Notes: " + explanation (<= 200 tokens) + "\n\nText:" + last k context tokens (raw token ids).
The tail-only arm has an empty explanation, so paired arms differ only in the explanation.
Arm names: tail{k} | E | E+tail{k} | shufE+tail{k}, where E names an explanation file in the data directory
(sum -> summaries.jsonl, psum -> summaries_processed.jsonl, any other name -> expl_<name>.jsonl; rows {id, summary|text})
and shufE uses the explanation of a different example (a fixed derangement). "E>F" trains on E and tests on F (zero-shot legibility). Optional ":n{N}" limits reader-train rows,
":s{S}" sets the seed (LoRA init and data order), e.g. "sum+tail64:n5000:s1".
Writes readers/<arm>.json (FVE at init and after training, timing) and readers/<arm>.err.npy (per-test-example
squared error) for paired bootstrap.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from common import BOS, SITE, Reader, fve, load_truncated, log, pad_batch, unit

MAX_EXPL = 200


def parse_arm(spec):
    parts = spec.split(":")
    arm = {"name": spec, "expl": None, "test_expl": None, "k": 0, "n": None, "seed": 0}
    for p in parts[1:]:
        if p.startswith("n"):
            arm["n"] = int(p[1:])
        elif p.startswith("s"):
            arm["seed"] = int(p[1:])
    for piece in parts[0].split("+"):
        if piece.startswith("tail"):
            arm["k"] = int(piece[4:])
        elif ">" in piece:  # zero-shot transfer: train on explanations E, test on explanations F ("E>F")
            arm["expl"], arm["test_expl"] = piece.split(">")
        else:
            arm["expl"] = piece
    return arm


EXPL_FILES = {"sum": "summaries.jsonl", "psum": "summaries_processed.jsonl"}


def load_expl(data, name, tok, n):
    path = data / EXPL_FILES.get(name, f"expl_{name}.jsonl")
    toks = [[] for _ in range(n)]
    for l in open(path):
        s = json.loads(l)
        toks[s["id"]] = tok(s.get("summary", s.get("text", "")), add_special_tokens=False)["input_ids"]
    return toks


def build_inputs(rows, expl_tokens, arm, pre, post, deranged):
    seqs = []
    for i, r in enumerate(rows):
        e = []
        if arm["expl"]:
            src = arm["expl"][4:] if arm["expl"].startswith("shuf") else arm["expl"]
            e = expl_tokens[src][deranged[i] if arm["expl"].startswith("shuf") else i]
        tail = r["ids"][1:][-arm["k"]:] if arm["k"] else []
        seqs.append([BOS] + pre + e[:MAX_EXPL] + post + tail)
    return seqs


@torch.no_grad()
def predict(reader, seqs, dev, bs=32):
    reader.eval()
    out = torch.empty(len(seqs), reader.head.weight.shape[0])
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        ids, mask, last = pad_batch([seqs[i] for i in idx], dev)
        out[idx] = reader(ids, mask, last).float().cpu()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--arms", required=True, help="comma-separated arm specs")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=64, help="global batch")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head-lr", type=float, default=5e-5)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if cuda:
        torch.cuda.set_device(rank)
    dev = f"cuda:{rank}" if cuda else "cpu"
    data = Path(args.data)
    out = Path(args.out or data / "readers")
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    rows = [json.loads(l) for l in open(data / "examples.jsonl")]
    expl_tokens = {}
    pre = tok("Notes: ", add_special_tokens=False)["input_ids"]
    post = tok("\n\nText:", add_special_tokens=False)["input_ids"]
    perm = list(range(len(rows)))
    rng = random.Random(7)
    while True:  # derangement for the shuffled-summary control
        rng.shuffle(perm)
        if all(p != i for i, p in enumerate(perm)):
            break
    acts = torch.from_numpy(np.load(data / "acts_full.npy"))
    targets = unit(acts)
    train_idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    test_idx = [i for i, r in enumerate(rows) if r["split"] == "test"]
    t0 = time.time()
    backbone = load_truncated(args.model, SITE + 1, dev)
    reader = Reader(backbone, r=args.rank, alpha=2.0 * args.rank)
    load_sec = time.time() - t0
    for spec in args.arms.split(","):
        arm = parse_arm(spec)
        tag = spec.replace(":", "_").replace("+", "_").replace(">", "_to_")
        if (out / f"{tag}.json").exists():
            if rank == 0:
                log(f"skip {spec}: done")
            continue
        tr = train_idx[: arm["n"]] if arm["n"] else train_idx
        for e in (arm["expl"], arm["test_expl"]):
            if e:
                src = e[4:] if e.startswith("shuf") else e
                if src not in expl_tokens:
                    expl_tokens[src] = load_expl(data, src, tok, len(rows))
        seqs = build_inputs(rows, expl_tokens, arm, pre, post, perm)
        if arm["test_expl"]:  # test rows read the other explanations
            test_seqs = build_inputs(rows, expl_tokens, dict(arm, expl=arm["test_expl"]), pre, post, perm)
            for i in test_idx:
                seqs[i] = test_seqs[i]
        mu = targets[tr].mean(0, keepdim=True)
        reader.reset(1000 + arm["seed"])
        params = reader.trainable()
        opt = torch.optim.AdamW([{"params": params[2:], "lr": args.lr}, {"params": params[:2], "lr": args.head_lr}],
                                betas=(0.9, 0.999), weight_decay=0.0)
        base_lrs = [g["lr"] for g in opt.param_groups]
        steps = max(1, int(args.epochs * len(tr) / args.batch))
        warm = min(20, steps // 10 + 1)
        micro = args.batch // world
        g = random.Random(args.batch * 100003 + arm["seed"])
        order = []
        while len(order) < steps * args.batch:
            ep = list(tr)
            g.shuffle(ep)
            order += ep
        # init eval (rank 0 only, on test)
        res = {"arm": spec, "n_train": len(tr), "n_test": len(test_idx), "steps": steps, "global_batch": args.batch,
               "lr": args.lr, "head_lr": args.head_lr, "lora_rank": args.rank, "seed": arm["seed"],
               "mean_input_tokens_train": round(float(np.mean([len(seqs[i]) for i in tr])), 1)}
        if rank == 0:
            p0 = predict(reader, [seqs[i] for i in test_idx], dev)
            res["fve_init"], _, _ = fve(p0, targets[test_idx], mu)
        dist.barrier()
        reader.train()
        t1 = time.time()
        losses = []
        for step in range(steps):
            frac = step / steps
            scale = (step + 1) / warm if step < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
            for grp, lr in zip(opt.param_groups, base_lrs):
                grp["lr"] = lr * scale
            batch = order[step * args.batch + rank * micro: step * args.batch + (rank + 1) * micro]
            ids, mask, last = pad_batch([seqs[i] for i in batch], dev)
            pred = reader(ids, mask, last)
            loss = ((pred - targets[batch].to(dev)) ** 2).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for p in params:
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            opt.step()
            losses.append(loss.item())
            if rank == 0 and (step % 100 == 0 or step == steps - 1):
                log(f"{spec} step {step}/{steps} loss {np.mean(losses[-50:]):.4f}")
        if cuda:
            torch.cuda.synchronize()
        res["train_sec"] = round(time.time() - t1, 1)
        res["train_examples_per_sec"] = round(steps * args.batch / res["train_sec"], 1)
        res["final_train_loss_last50"] = round(float(np.mean(losses[-50:])), 4)
        if rank == 0:
            p = predict(reader, [seqs[i] for i in test_idx], dev)
            res["fve"], err, base = fve(p, targets[test_idx], mu)
            res["denominator"] = round(float(base.mean()), 5)
            res["peak_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1) if cuda else 0.0
            res["model_load_sec"] = round(load_sec, 1)
            np.save(out / f"{tag}.err.npy", err.numpy())
            json.dump(res, open(out / f"{tag}.json", "w"), indent=1)
            log(json.dumps(res))
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
