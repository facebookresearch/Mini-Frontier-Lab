"""
Development evaluator, on the public development stream /data/dev/dev_eval_v1.tokens (held-out FineWeb-Edu
documents, disjoint from the training shards):

    torchrun --standalone --nproc_per_node=8 eval_dev.py --recipe /app/submission \
        --ckpt-dir /app/submission/checkpoint --stream /data/dev/dev_eval_v1.tokens --out dev.json

Protocol v2 (the default): every window is fed as [EOT] + window and the same targets are scored (v1: the window
alone). Stream s of GPT-2 tokens, windows k = 0 .. n-1 with n = (len(s) - 1) // 2048: inputs s[k*2048:(k+1)*2048],
targets s[k*2048+1:(k+1)*2048+1], each window scored from an empty context.
Metric: mean NLL (nats per token) over all scored targets; bits per byte = total NLL /
ln 2 / the scored targets' UTF-8 bytes.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

GPT = GPTConfig = None  # models are loaded through the recipe's model.py (--recipe)

STREAM_SHA256 = "e22a3b50e57ddf6fd683f5a20292bfbd00ee91076929ff94b6f635ff75221ec6"  # dev stream v1
WINDOW = 2048


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["config"])
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device=device)
    model.init_weights()  # buffers (rotary); weights are overwritten below
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    assert not unexpected and all("cos" in m or "sin" in m for m in missing), (missing, unexpected)
    model.eval()
    return model, ck


def load_from_recipe(recipe_dir, ckpt_dir, device):
    """The submission's own model.py exposes load(ckpt_dir) -> model with model(idx) -> logits."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("submission_model", str(Path(recipe_dir) / "model.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(recipe_dir))
    spec.loader.exec_module(mod)
    model = mod.load(ckpt_dir, device=device)
    model.eval()
    return model, {}


def token_bytes_table():
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    return np.array([len(enc.decode_single_token_bytes(t)) for t in range(enc.n_vocab)], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--ckpt-dir", default="", help="checkpoint directory passed to load(); default: parent of --ckpt")
    ap.add_argument("--stream", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--skip-hash", action="store_true")
    ap.add_argument("--window", type=int, default=2048, help="2048 = protocol v1; other values for side comparisons only")
    ap.add_argument("--max-tokens", type=int, default=0, help="score only the first N stream tokens (side comparisons)")
    ap.add_argument("--protocol", choices=["v1", "v2"], default="v2", help="v2: feed [EOT] + window (default); v1: window only")
    ap.add_argument("--recipe", required=True, help="the recipe directory whose model.py load(<ckpt dir>) builds the model")
    ap.add_argument("--prepend-bos", action="store_true", help="alias for --protocol v2")
    args = ap.parse_args()
    if args.prepend_bos:
        args.protocol = "v2"
    args.prepend_bos = args.protocol == "v2"
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        dist.init_process_group("nccl")
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    t0 = time.time()
    if rank == 0 and not args.skip_hash and args.window == 2048 and args.max_tokens == 0:
        assert hashlib.sha256(Path(args.stream).read_bytes()).hexdigest() == STREAM_SHA256, "eval stream hash mismatch"
    header = np.fromfile(args.stream, dtype=np.int32, count=256)
    stream = np.memmap(args.stream, dtype=np.uint16, mode="r", offset=1024, shape=(int(header[2]),))
    window = args.window
    limit = len(stream) if args.max_tokens <= 0 else min(len(stream), args.max_tokens + 1)
    n_win = (limit - 1) // window
    if args.recipe:
        model, ck = load_from_recipe(args.recipe, args.ckpt_dir or str(Path(args.ckpt).parent), device)
    else:
        model, ck = load_model(args.ckpt, device)
    tb = torch.from_numpy(token_bytes_table()).to(device)
    mine = list(range(rank, n_win, world))
    win_nll = torch.zeros(n_win, dtype=torch.float64, device=device)
    win_bytes = torch.zeros(n_win, dtype=torch.float64, device=device)
    with torch.no_grad():
        for i in range(0, len(mine), args.batch):
            ks = mine[i:i + args.batch]
            rows = np.stack([np.asarray(stream[k * window:(k + 1) * window + 1], dtype=np.int64) for k in ks])
            xy = torch.from_numpy(rows).to(device)
            if args.prepend_bos:
                bos = torch.full((len(ks), 1), 50256, dtype=xy.dtype, device=device)
                logits = model(torch.cat([bos, xy[:, :-1]], 1))[:, 1:]
            else:
                logits = model(xy[:, :-1])
            nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), xy[:, 1:].reshape(-1), reduction="none")
            nll = nll.view(len(ks), window).double().sum(1)
            idx = torch.tensor(ks, device=device)
            win_nll[idx] = nll
            win_bytes[idx] = tb[xy[:, 1:]].double().sum(1)
    if ddp:
        dist.all_reduce(win_nll)
        dist.all_reduce(win_bytes)
    if rank == 0:
        total_nll = win_nll.sum().item()
        n_tok = n_win * window
        n_bytes = win_bytes.sum().item()
        per_win = (win_nll / window).cpu().numpy()
        res = {"ckpt": str(args.ckpt), "step": ck.get("step"), "train_tokens": ck.get("tokens"),
               "nll_nats_per_token": total_nll / n_tok, "bits_per_byte": total_nll / math.log(2) / n_bytes,
               "windows": n_win, "scored_tokens": n_tok, "scored_bytes": int(n_bytes),
               "window_nll_sd": float(per_win.std()), "eval_sec": round(time.time() - t0, 1),
               "stream_sha256": STREAM_SHA256 if (args.window == 2048 and args.max_tokens == 0 and not args.skip_hash) else None,
               "protocol": args.protocol,
               "stream": str(args.stream), "window": window}
        Path(args.out).write_text(json.dumps(res, indent=1))
        np.save(str(Path(args.out).with_suffix(".windows.npy")), per_win.astype(np.float32))
        print(json.dumps(res))
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
