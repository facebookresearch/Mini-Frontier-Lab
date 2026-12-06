#!/usr/bin/env python3
"""Pinned bits-per-byte evaluator, protocol v2.

Stream: a token .bin (llm.c header, uint16; every document = BOS 32767 + tokens), e.g. dev_v1.bin.
Window k = 0 .. floor((L-1)/2048)-1 feeds [BOS] + s[2048k : 2048k+2048] (2,049 positions) from an empty context;
the BOS position's prediction is dropped, so the targets are s[2048k+1 : 2048k+2049] and every stream token after
s[0] is predicted exactly once. Targets equal to BOS carry 0 bytes and are excluded from both sums.
    bpb = sum(NLL nats over scored targets) / ln 2 / sum(UTF-8 bytes of scored targets)
Logits are computed in the model's own precision; cross-entropy in FP32. BOS = 32767 of the 32k tokenizer.

Library use (inside a trainer):   res = evaluate_stream(model, stream, token_bytes, device, rank, world)
CLI:  torchrun --standalone --nproc_per_node=8 eval_bpb.py --model-py submission/model.py --ckpt submission/ckpt \
                   --stream dev_v1.bin --tokenizer tokenizer_v1 --out res.json
The submission's model.py must define load(ckpt_dir, device) -> callable(idx LongTensor[B, T]) -> logits [B, T, V].
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

BOS_ID = 32767
WINDOW = 2048
MAGIC = 20240520


def read_stream(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == MAGIC and header[1] == 1, f"bad header in {path}"
    return np.memmap(path, dtype=np.uint16, mode="r", offset=1024, shape=(int(header[2]),))


@torch.no_grad()
def evaluate_stream(model, stream, token_bytes, device, rank=0, world=1, batch=16, max_windows=0, autocast=True):
    """Returns dict(bpb, nll_per_token, windows, scored_tokens, scored_bytes). Collective when world > 1."""
    n_win = (len(stream) - 1) // WINDOW
    if max_windows:
        n_win = min(n_win, max_windows)
    tb = torch.as_tensor(np.asarray(token_bytes), dtype=torch.float64, device=device)
    sums = torch.zeros(3, dtype=torch.float64, device=device)  # nll, bytes, tokens
    mine = list(range(rank, n_win, world))
    for i in range(0, len(mine), batch):
        ks = mine[i:i + batch]
        rows = np.stack([np.asarray(stream[k * WINDOW:(k + 1) * WINDOW + 1], dtype=np.int64) for k in ks])
        xy = torch.from_numpy(rows).to(device)
        inp = torch.cat([torch.full((len(ks), 1), BOS_ID, dtype=xy.dtype, device=device), xy[:, :-1]], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast and str(device).startswith("cuda")):
            logits = model(inp)
        logits = logits[:, 1:].float()
        tgt = xy[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none").double()
        nb = tb[tgt.reshape(-1)]
        scored = nb > 0
        sums[0] += nll[scored].sum()
        sums[1] += nb.sum()
        sums[2] += scored.sum()
    if world > 1:
        torch.distributed.all_reduce(sums)
    nll, nbytes, ntok = sums.tolist()
    return {"bpb": nll / math.log(2) / nbytes, "nll_per_token": nll / ntok, "windows": n_win,
            "scored_tokens": int(ntok), "scored_bytes": int(nbytes), "protocol": "v2-bos32767-w2048"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-py", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stream", required=True)
    ap.add_argument("--tokenizer", required=True, help="directory with token_bytes.npy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-windows", type=int, default=0)
    a = ap.parse_args()
    ddp = "RANK" in os.environ
    if ddp:
        torch.distributed.init_process_group("nccl")
        rank, world = torch.distributed.get_rank(), torch.distributed.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    device = torch.device("cuda", torch.cuda.current_device())
    spec = importlib.util.spec_from_file_location("submission_model", a.model_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.load(a.ckpt, device)
    t0 = time.time()
    res = evaluate_stream(model, read_stream(a.stream), np.load(os.path.join(a.tokenizer, "token_bytes.npy")),
                          device, rank, world, a.batch, a.max_windows)
    res["eval_sec"] = round(time.time() - t0, 1)
    if rank == 0:
        res["stream"] = os.path.basename(a.stream)
        res["stream_sha256"] = sha256_file(a.stream)
        json.dump(res, open(a.out, "w"), indent=1)
        print(json.dumps(res))
    if ddp:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
