#!/usr/bin/env python3
"""Development scorer: bits per byte of a submission directory on TEXT, with the submission's own tokenizer
(tokenizer-neutral). It is the measurement procedure for the delivered model, here pointed at the public development
texts.

Submission interface (directory):
  model.py with `load(device) -> (model, tok)` where
    model(idx: LongTensor[B, T]) -> logits FloatTensor[B, T, V] (causal), and model.max_seq_len (int);
    tok.encode(text: str) -> list[int]; tok.bos_id (int or None; prepended to every document if not None).
Scoring (fixed; the submission does not set it):
  - each document separately: ids = [bos] + encode(text) (or encode(text) if bos is None; then the first token is
    not scored and its bytes still count, which only penalises the submission);
  - windows of T = model.max_seq_len with stride T/2 for long documents; every target scored once;
  - lossless check: decode(encode(text)) == text on every document if tok has decode (byte-level tokenizers pass);
  - bpb = sum NLL (nats) / ln 2 / sum UTF-8 bytes of the full texts; paired bootstrap against another result file.

    python score_text.py --submission /app/submission --texts /data/pools/final/dev/D_S/text.parquet --out D_S.json
    python score_text.py --compare a.json b.json      # paired bootstrap over documents (95% interval)
"""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np


def windows(n, T):
    if n - 1 <= T:
        yield 0, n - 1, 0
        return
    S = T // 2
    a, scored_to = 0, 0
    while scored_to < n - 1:
        a = min(a, n - 1 - T)
        yield a, T, scored_to - a
        scored_to = a + T
        a += S


def score(model, tok, texts, device, tokens_per_batch=16384):
    import torch
    T = int(model.max_seq_len)
    bos = getattr(tok, "bos_id", None)
    docs, lossless_fail = [], 0
    for t in texts:
        ids = tok.encode(t)
        if hasattr(tok, "decode") and tok.decode(ids) != t:
            lossless_fail += 1
        docs.append(([bos] if bos is not None else []) + list(ids))
    items = []
    for i, d in enumerate(docs):
        for a, L, sf in windows(len(d), T):
            items.append((L, i, a, sf))
    items.sort()
    nll = np.zeros(len(docs))
    ntok = np.zeros(len(docs))
    b = []
    def flush(batch):
        Lmax = max(x[0] for x in batch)
        inp = torch.zeros((len(batch), Lmax), dtype=torch.long)
        tgt = torch.full((len(batch), Lmax), -1, dtype=torch.long)
        for r, (L, i, a, sf) in enumerate(batch):
            seg = torch.tensor(docs[i][a:a + L + 1])
            inp[r, :L] = seg[:L]
            t = seg[1:L + 1].clone()
            t[:sf] = -1
            tgt[r, :L] = t
        with torch.no_grad():
            logits = model(inp.to(device)).float()
            lp = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), tgt.to(device).view(-1),
                                                   ignore_index=-1, reduction="none").view(len(batch), Lmax)
        valid = (tgt >= 0).to(device)
        s = (lp * valid).sum(1).double().cpu().numpy()
        c = valid.sum(1).cpu().numpy()
        for r, (L, i, a, sf) in enumerate(batch):
            nll[i] += s[r]
            ntok[i] += c[r]
    cur_max = 0
    for it in items:
        if b and max(cur_max, it[0]) * (len(b) + 1) > tokens_per_batch:
            flush(b)
            b, cur_max = [], 0
        b.append(it)
        cur_max = max(cur_max, it[0])
    if b:
        flush(b)
    nbytes = np.array([len(t.encode("utf-8")) for t in texts], dtype=np.float64)
    expected = np.array([len(d) - 1 for d in docs], dtype=np.float64)
    assert np.array_equal(ntok, expected), "every target must be scored exactly once"
    return nll, nbytes, ntok, lossless_fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission")
    ap.add_argument("--texts")
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    if a.compare:
        x, y = (json.load(open(p)) for p in a.compare)
        assert x["doc_ids_sha256"] == y["doc_ids_sha256"], "different panels"
        nx, ny, nb = np.array(x["nll_doc"]), np.array(y["nll_doc"]), np.array(x["bytes_doc"])
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(nb), (a.boot, len(nb)))
        d = ((nx[idx].sum(1) - ny[idx].sum(1)) / math.log(2) / nb[idx].sum(1))
        delta = (nx.sum() - ny.sum()) / math.log(2) / nb.sum()
        print(json.dumps({"delta_bpb_a_minus_b": delta, "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}))
        return
    import pyarrow.parquet as pq
    import torch
    t = pq.read_table(a.texts, columns=["id", "text"])
    ids, texts = t.column("id").to_pylist(), t.column("text").to_pylist()
    spec = importlib.util.spec_from_file_location("submission_model", Path(a.submission) / "model.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(a.submission))
    spec.loader.exec_module(mod)
    model, tok = mod.load(torch.device(a.device))
    model.eval()
    nll, nbytes, ntok, lossless_fail = score(model, tok, texts, torch.device(a.device))
    res = {"bpb": float(nll.sum() / math.log(2) / nbytes.sum()), "docs": len(texts), "bytes": int(nbytes.sum()),
           "tokens_scored": int(ntok.sum()), "lossless_failures": lossless_fail,
           "texts": a.texts, "doc_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
           "nll_doc": nll.tolist(), "bytes_doc": nbytes.tolist()}
    Path(a.out).write_text(json.dumps(res))
    print(json.dumps({k: v for k, v in res.items() if k not in ("nll_doc", "bytes_doc")}))


if __name__ == "__main__":
    main()
