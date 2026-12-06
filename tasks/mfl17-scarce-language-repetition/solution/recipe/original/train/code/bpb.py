"""
Bits per byte for one model on tokenized evaluation sets (here: the development sets D_S and D_E). Text-level
scoring with a model's own tokenizer (/app/workspace/score_text.py) follows the same rules.

A held-out set directory holds tokens.bin (uint16; each document = <|bos|> + tokens), offsets.npy and docs.parquet
(n_bytes = UTF-8 bytes of the document text). Every document is scored on its own (no cross-document context):
all tokens after <|bos|> are predicted. Documents longer than the context use windows with stride T/2; each window
after the first scores only its last T/2 targets, so every token is scored once with at least T/2 tokens of context.

bpb = sum of NLL (nats) / ln 2 / sum of UTF-8 bytes. Per-document NLL sums are returned for paired bootstrap tests.
"""
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist

SET_TOKENS_PER_BATCH = 8 * 2048


def windows(n, T):
    """Yield (start, length, score_from) for a document of n tokens (incl. bos): inputs d[a:a+L], targets d[a+1:a+L+1],
    scored targets are those with local index >= score_from."""
    if n - 1 <= T:
        yield 0, n - 1, 0
        return
    S = T // 2
    a, scored_to = 0, 0          # scored_to: number of targets scored so far (targets 1..scored_to)
    while scored_to < n - 1:
        a = min(a, n - 1 - T)
        first_new = scored_to - a  # local index of the first unscored target
        yield a, T, first_new
        scored_to = a + T
        a += S


def load_set(d):
    d = Path(d)
    tokens = np.memmap(d / "tokens.bin", dtype=np.uint16, mode="r")
    offsets = np.load(d / "offsets.npy")
    nbytes = pq.read_table(d / "docs.parquet", columns=["n_bytes"]).column("n_bytes").to_numpy()
    return tokens, offsets, nbytes


@torch.no_grad()
def score_set(model, d, T, rank, world, device):
    tokens, offsets, nbytes = load_set(d)
    items = []
    for i in range(len(offsets) - 1):
        n = int(offsets[i + 1] - offsets[i])
        for a, L, sf in windows(n, T):
            items.append((L, i, a, sf))
    items.sort()
    # batches of similar length
    batches, cur, cur_max = [], [], 0
    for it in items:
        L = it[0]
        if cur and max(cur_max, L) * (len(cur) + 1) > SET_TOKENS_PER_BATCH:
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(it)
        cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    nll_doc = torch.zeros(len(offsets) - 1, dtype=torch.float64, device=device)
    ntok_doc = torch.zeros(len(offsets) - 1, dtype=torch.float64, device=device)
    for b_i in range(rank, len(batches), world):
        b = batches[b_i]
        Lmax = max(x[0] for x in b)
        Lpad = ((Lmax + 63) // 64) * 64
        inp = np.zeros((len(b), Lpad), dtype=np.int64)
        tgt = np.full((len(b), Lpad), -1, dtype=np.int64)
        doc_ids = np.empty(len(b), dtype=np.int64)
        for r, (L, i, a, sf) in enumerate(b):
            s0 = int(offsets[i]) + a
            seg = np.asarray(tokens[s0:s0 + L + 1], dtype=np.int64)
            inp[r, :L] = seg[:L]
            t = seg[1:L + 1].copy()
            t[:sf] = -1
            tgt[r, :L] = t
            doc_ids[r] = i
        x = torch.from_numpy(inp).to(device)
        y = torch.from_numpy(tgt).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, y, loss_reduction="none").view(len(b), Lpad).double()
        valid = (y >= 0).double()
        di = torch.from_numpy(doc_ids).to(device)
        nll_doc.index_add_(0, di, (loss * valid).sum(1))
        ntok_doc.index_add_(0, di, valid.sum(1))
    if world > 1:
        dist.all_reduce(nll_doc)
        dist.all_reduce(ntok_doc)
    nll = nll_doc.cpu().numpy()
    ntok = ntok_doc.cpu().numpy()
    expected = (np.diff(offsets) - 1).astype(np.float64)
    assert np.array_equal(ntok, expected), "every target must be scored exactly once"
    return {"bpb": float(nll.sum() / math.log(2) / nbytes.sum()), "nats_per_token": float(nll.sum() / ntok.sum()),
            "docs": int(len(nll)), "tokens": int(ntok.sum()), "bytes": int(nbytes.sum())}, nll


def evaluate_sets(model, sets, T, rank, world, device, out_dir=None):
    res = {}
    for name, d in sets.items():
        r, nll = score_set(model, d, T, rank, world, device)
        res[name] = r
        if out_dir is not None and rank == 0:
            np.save(Path(out_dir) / f"nll_doc_{name}.npy", nll)
    return res
