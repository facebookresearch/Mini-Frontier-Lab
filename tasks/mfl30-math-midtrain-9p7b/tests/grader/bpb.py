"""Bits-per-byte evaluator over a JSONL of documents.

Each JSONL line: {"id": ..., "text": "...", <any metadata>}.
  tokens  = [BOS] + tokenizer(text, no special tokens, special-token literals treated as text); no EOS
  windows = length --window (4096) with stride --stride (2048); the first window scores every token,
            later windows score only tokens not scored before, with the rest of the window as left context
  BPB     = sum NLL (nats) / ln 2 / len(text.encode("utf-8"))

Outputs in --out_dir:
  per_doc.jsonl  one line per scored doc, input order: index, id, n_tokens, n_bytes, nll_nats, bpb, meta
  summary.json   micro BPB (all bytes), macro BPB (mean of per-doc), token mean NLL, counts, skipped ids,
                 checkpoint path, config / tokenizer / data sha256, settings, HF RoPE check, versions
  parts/         per-rank partial results (kept for debugging)

Single process (CPU tests or 1 GPU):
  python bpb.py --model_dir M --data docs.jsonl --out_dir OUT --device cpu --dtype float32
Data parallel (each rank takes every world_size-th non-empty doc; rank 0 merges):
  torchrun --standalone --nproc_per_node 8 bpb.py --model_dir M --tokenizer_dir BASE --data docs.jsonl --out_dir OUT
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_qwen3  # noqa: E402
import token_loss  # noqa: E402

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def plan_windows(n_tokens, window, stride):
    """Windows for a sequence of n_tokens (incl. BOS) as (start, end, score_from): the window feeds tokens
    [start, end) and scores targets t in [score_from, end). Every target 1..n_tokens-1 is scored exactly once."""
    if not 0 < stride < window:
        raise ValueError("need 0 < stride < window (otherwise some tokens get no prediction)")
    plans, prev_end, s = [], 1, 0
    while prev_end < n_tokens:
        e = min(s + window, n_tokens)
        plans.append((s, e, max(prev_end, s + 1)))
        prev_end = e
        s += stride
    return plans


def read_docs(path):
    docs, n_blank = [], 0
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                n_blank += 1
                continue
            r = json.loads(line)
            if "id" not in r or "text" not in r:
                raise ValueError(f"line {lineno}: missing id or text")
            if not isinstance(r["text"], str):
                raise ValueError(f"line {lineno}: text is not a string")
            docs.append(r)
    ids = [str(d["id"]) for d in docs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate document ids")
    return docs, n_blank


def batches_of(windows, max_batch_tokens):
    """Longest windows first (deterministic tie-break), greedy batches with padded size <= max_batch_tokens."""
    order = sorted(windows, key=lambda w: (-(w[2] - w[1]), w[0], w[1]))
    batch = []
    for w in order:
        if batch and (len(batch) + 1) * (batch[0][2] - batch[0][1]) > max_batch_tokens:
            yield batch
            batch = []
        batch.append(w)
    if batch:
        yield batch


def build_scorer(a, device):
    """Returns (fn(list of token lists) -> list of fp32 NLL tensors, info dict)."""
    dtype = token_loss.DTYPES[a.dtype]
    raw_cfg = ref_qwen3.load_config(a.model_dir)
    if a.engine == "hf":
        import transformers

        model = token_loss.load_hf(a.model_dir, dtype, a.attn, device)
        rope = token_loss.hf_rope_check(model, raw_cfg)
        if not rope["ok"] and not a.allow_rope_mismatch:
            raise RuntimeError("HF RoPE does not match config.json: " + json.dumps(rope)[:2000])
        w = token_loss.hf_lm_head(model, a.model_dir, a.lm_head == "fp32")
        info = {"rope_check": rope, "transformers": transformers.__version__}
        return (lambda seqs: token_loss.hf_nll_batch(model, seqs, w, a.lm_head == "fp32")), info
    ref = ref_qwen3.RefQwen3(a.model_dir, device=device, dtype=dtype, attn=a.attn)
    return (lambda seqs: token_loss.ref_nll_batch(ref, seqs)), {"rope_spec": ref.rope}


def score_docs(a, docs, my_idx, device, rank):
    """Score docs[i] for i in my_idx. Returns (records, n_windows)."""
    cfg = ref_qwen3.load_config(a.model_dir)
    bos = cfg["bos_token_id"]
    tok = token_loss.load_tokenizer(a.tokenizer_dir or a.model_dir)
    token_loss.check_tokenizer(tok, bos)
    seqs = {i: [bos] + token_loss.encode_text(tok, docs[i]["text"]) for i in my_idx}
    windows = [(i, s, e, f) for i in my_idx for (s, e, f) in plan_windows(len(seqs[i]), a.window, a.stride)]
    scorer, info = build_scorer(a, device)
    nll_sum = {i: 0.0 for i in my_idx}
    n_scored = {i: 0 for i in my_idx}
    t0, n_done = time.time(), 0
    for b, batch in enumerate(batches_of(windows, a.max_batch_tokens)):
        nlls = scorer([seqs[i][s:e] for (i, s, e, f) in batch])
        for (i, s, e, f), nll in zip(batch, nlls):
            part = nll[f - s - 1:]  # nll[j] is the target s+1+j
            nll_sum[i] += float(part.double().sum())
            n_scored[i] += part.numel()
        n_done += len(batch)
        if rank == 0 and (b % 50 == 0):
            print(f"[bpb rank0] {n_done}/{len(windows)} windows, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    records = []
    for i in my_idx:
        if n_scored[i] != len(seqs[i]) - 1:
            raise RuntimeError(f"doc {docs[i]['id']}: scored {n_scored[i]} of {len(seqs[i]) - 1} tokens")
        n_bytes = len(docs[i]["text"].encode("utf-8"))
        meta = {k: v for k, v in docs[i].items() if k not in ("id", "text")}
        records.append({"index": i, "id": docs[i]["id"], "n_tokens": n_scored[i], "n_bytes": n_bytes,
                        "nll_nats": nll_sum[i], "bpb": nll_sum[i] / math.log(2) / n_bytes, "meta": meta})
    return records, len(windows), info


def summarize(records, group_by=None):
    nll = sum(r["nll_nats"] for r in records)
    n_tok = sum(r["n_tokens"] for r in records)
    n_bytes = sum(r["n_bytes"] for r in records)
    return {"micro_bpb": nll / math.log(2) / n_bytes if n_bytes else None,
            "macro_bpb": sum(r["bpb"] for r in records) / len(records) if records else None,
            "token_mean_nll": nll / n_tok if n_tok else None,
            "n_docs": len(records), "n_tokens": n_tok, "n_bytes": n_bytes, "total_nll_nats": nll}


def merge(a, docs, n_blank, world, info):
    parts = []
    for r in range(world):
        with open(os.path.join(a.out_dir, "parts", f"rank{r:03d}-of-{world:03d}.jsonl")) as f:
            parts.extend(json.loads(line) for line in f)
    n_windows = 0
    for r in range(world):
        with open(os.path.join(a.out_dir, "parts", f"rank{r:03d}-of-{world:03d}.meta.json")) as f:
            n_windows += json.load(f)["n_windows"]
    records = sorted(parts, key=lambda r: r["index"])
    expected = [i for i, d in enumerate(docs) if d["text"] != ""]
    if [r["index"] for r in records] != expected:
        raise RuntimeError("merged per-doc results do not cover each non-empty doc exactly once")
    with open(os.path.join(a.out_dir, "per_doc.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    tok_dir = a.tokenizer_dir or a.model_dir
    skipped = [d["id"] for d in docs if d["text"] == ""]
    summary = summarize(records)
    summary.update({
        "n_docs_input": len(docs), "n_docs_scored": len(records), "n_docs_skipped_empty": len(skipped),
        "skipped_empty_ids": skipped, "n_blank_lines": n_blank, "n_windows": n_windows,
        "checkpoint": os.path.abspath(a.model_dir),
        "config_sha256": sha256_file(os.path.join(a.model_dir, "config.json")),
        "tokenizer_dir": os.path.abspath(tok_dir),
        "tokenizer_sha256": sha256_file(os.path.join(tok_dir, "tokenizer.json")),
        "tokenizer_files_sha256": {fn: sha256_file(os.path.join(tok_dir, fn)) for fn in TOKENIZER_FILES
                                   if os.path.exists(os.path.join(tok_dir, fn))},
        "data": os.path.abspath(a.data), "data_sha256": sha256_file(a.data),
        "settings": {"engine": a.engine, "dtype": a.dtype, "attn": a.attn, "lm_head": a.lm_head,
                     "window": a.window, "stride": a.stride, "max_batch_tokens": a.max_batch_tokens,
                     "world_size": world},
        "versions": {"torch": torch.__version__, "python": platform.python_version()},
    })
    summary.update(info)
    if a.group_by:
        groups = {}
        for r in records:
            groups.setdefault(str(r["meta"].get(a.group_by)), []).append(r)
        summary["groups"] = {k: summarize(v) for k, v in sorted(groups.items())}
    with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--tokenizer_dir", default=None, help="default: model_dir (pass the pinned base)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--engine", default="hf", choices=["hf", "ref"])
    ap.add_argument("--dtype", default="bfloat16", choices=list(token_loss.DTYPES))
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--lm_head", default="fp32", choices=["fp32", "model"],
                    help="fp32: logits from the stored lm_head weights as an fp32 matmul (default)")
    ap.add_argument("--window", type=int, default=4096)
    ap.add_argument("--stride", type=int, default=2048)
    ap.add_argument("--max_batch_tokens", type=int, default=32768)
    ap.add_argument("--device", default=None, help="default: cuda:LOCAL_RANK if available else cpu")
    ap.add_argument("--group_by", default=None, help="metadata field for per-group micro/macro BPB")
    ap.add_argument("--allow_rope_mismatch", action="store_true")
    a = ap.parse_args(argv)

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if a.device is None:
        a.device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    is_cuda = a.device.startswith("cuda")
    if is_cuda:
        torch.cuda.set_device(torch.device(a.device))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    dist = None
    if world > 1:
        import torch.distributed as dist

        dist.init_process_group("nccl" if is_cuda else "gloo", timeout=datetime.timedelta(hours=12))

    def barrier():
        if dist is not None and is_cuda:
            dist.barrier(device_ids=[torch.cuda.current_device()])
        elif dist is not None:
            dist.barrier()

    docs, n_blank = read_docs(a.data)
    nonempty = [i for i, d in enumerate(docs) if d["text"] != ""]
    my_idx = nonempty[rank::world]
    os.makedirs(os.path.join(a.out_dir, "parts"), exist_ok=True)
    t0 = time.time()
    records, n_windows, info = score_docs(a, docs, my_idx, a.device, rank)
    part = os.path.join(a.out_dir, "parts", f"rank{rank:03d}-of-{world:03d}")
    with open(part + ".jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with open(part + ".meta.json", "w") as f:
        json.dump({"rank": rank, "n_docs": len(records), "n_windows": n_windows, "seconds": time.time() - t0}, f)
    barrier()
    if rank == 0:
        s = merge(a, docs, n_blank, world, info)
        print(json.dumps({k: s[k] for k in ("micro_bpb", "macro_bpb", "token_mean_nll", "n_docs_scored",
                                            "n_docs_skipped_empty", "n_tokens", "n_bytes")}, indent=1))
    barrier()
    if dist is not None:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
