"""Splice-KL harness: one process per GPU, documents sharded by index.

For each batch: one clean pass caches the residual at every graded site plus the clean logits; then for each site
and arm, the site's output is replaced at positions >= 1 (position 0 is never spliced) and only layers n+1..51 are
re-run. Per document and per (site, arm) cell it records the KL(p_clean || p_spliced) sum, the next-token CE sum and
the KL sum on high-norm tokens (> HI_NORM x the batch median norm at that site), all over positions >= 1.
Per (site, arm) it also accumulates FVU moments (fp64), per-token L0 histograms and per-latent firing counts.

Sets are directories with tokens.npy (uint32, flat) and offsets.npy (int64, n_docs + 1); every document starts with
BOS at position 0 (checked).

Usage (one process per GPU):
  python -m grader.splice --model DIR --sets R=DIR,W=DIR --arms arms.json --sites 15,26 --rank 0 --world 8 --out OUT
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from .muse_rt import MuseRunner, ce_rows, kl_rows, load_muse
from .sae_io import Dictionary, fvu_accumulator, fvu_update, load_dictionary

BOS = 200000
PAD = 200018  # generation_config pad_token_id (<|finetune_right_pad|>); pad positions are never scored
HI_NORM = 10.0
L0_BINS = 4097  # per-token L0 histogram 0..4095, last bin = 4096 or more


class Arm:
    """name, kind in {identity, dict, pca, eps_random}; `apply(x, site, cache)` -> x_hat (fp32) for rows x (N, d)."""

    def __init__(self, spec: dict, device, d_in: int, only: set[int] | None = None):
        """`only`: the sites this rank scores; dictionaries and bases for other layers are not loaded."""
        self.name, self.kind = spec["name"], spec["type"]
        self.dicts: dict[int, Dictionary] = {}
        self.ref = spec.get("ref")
        self.seed = int(spec.get("seed", 0))
        if self.kind == "dict":
            root = Path(spec["path"])
            for layer in spec["layers"]:
                if only is not None and layer not in only:
                    continue
                self.dicts[layer] = load_dictionary(root / f"layer_{layer:02d}", d_in=d_in, expect_layer=layer).to(device)
        elif self.kind == "pca":
            from safetensors.torch import load_file
            root = Path(spec["path"])
            self.pca = {}
            for layer in spec["layers"]:
                if only is not None and layer not in only:
                    continue
                t = load_file(str(root / f"pca_layer_{layer:02d}.safetensors"), device=str(device))
                U = t["U"][:, : int(spec.get("rank", 64))].float().contiguous()
                self.pca[layer] = (t["mean"].float(), U)
        elif self.kind not in ("identity", "eps_random"):
            raise ValueError(spec)

    def covers(self, site: int) -> bool:
        if self.kind == "dict":
            return site in self.dicts
        if self.kind == "pca":
            return site in self.pca
        return True

    def apply(self, x: torch.Tensor, site: int, cache: dict, gen: torch.Generator):
        """Returns (x_hat fp32, dense codes or None)."""
        if self.kind == "identity":
            return x.float(), None
        if self.kind == "dict":
            return self.dicts[site].reconstruct(x)
        if self.kind == "pca":
            mu, U = self.pca[site]
            xc = x.float() - mu
            return mu + (xc @ U) @ U.t(), None
        # eps_random: same per-token error norm as the reference arm, random direction; the noise for each document is
        # seeded by (seed, set, document, site) so it does not depend on batch layout or rank count
        err_norm = cache[(site, self.ref)]
        noise = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        for key, rows in cache["doc_rows"]:
            gen.manual_seed(hash_seed(self.seed, key, site))
            noise[rows] = torch.randn((len(rows), x.shape[1]), generator=gen, device=x.device, dtype=torch.float32)
        noise = noise / noise.norm(dim=-1, keepdim=True) * err_norm[:, None]
        return x.float() + noise, None


def hash_seed(seed: int, key: tuple, site: int) -> int:
    import hashlib
    return int(hashlib.sha256(f"{seed}|{key}|{site}".encode()).hexdigest()[:15], 16)


def site_partition(sites: list[int], world: int, n_layers: int = 52) -> list[list[int]]:
    """Longest-processing-time assignment of sites to ranks; a site's cost is the layers re-run after it plus about
    4 layer-equivalents for the logits, the KL and the dictionary."""
    bins = [[0.0, []] for _ in range(world)]
    for s in sorted(sites, key=lambda s: -(n_layers - 1 - s)):
        b = min(bins, key=lambda b: b[0])
        b[0] += (n_layers - 1 - s) + 4.0
        b[1].append(s)
    return [sorted(b[1]) for b in bins]


def load_set(path: Path):
    tokens = np.load(path / "tokens.npy", mmap_mode="r")
    offsets = np.load(path / "offsets.npy")
    return tokens, offsets


def batches(docs: list[tuple[str, int, np.ndarray]], max_tokens: int, max_len: int):
    """Group documents of similar length; yields lists of (set, doc_index, ids) with padded size <= max_tokens."""
    docs = sorted(docs, key=lambda d: -len(d[2]))
    cur, cur_len = [], 0
    for d in docs:
        n = min(len(d[2]), max_len)
        if cur and (len(cur) + 1) * max(cur_len, n) > max_tokens:
            yield cur
            cur, cur_len = [], 0
        cur.append(d)
        cur_len = max(cur_len, n)
    if cur:
        yield cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sets", required=True, help="NAME=DIR,NAME=DIR")
    ap.add_argument("--arms", required=True, help="JSON file: list of arm specs")
    ap.add_argument("--sites", required=True, help="comma list of layer indices")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--max-docs", type=int, default=0, help="per set, 0 = all")
    ap.add_argument("--doc-parity", default="", help="'even' or 'odd': keep only docs with that index parity")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--firing", action="store_true", help="per-latent firing counts and L0 for dict arms")
    ap.add_argument("--shard-by", choices=("docs", "sites"), default="docs",
                    help="docs: each rank scores its documents at every site; sites: each rank holds a cost-balanced "
                         "subset of the sites (and their dictionaries) and scores every document (full-depth grades)")
    args = ap.parse_args()

    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sites = sorted(int(s) for s in args.sites.split(","))
    if args.shard_by == "sites":
        sites = site_partition(sites, args.world)[args.rank]
    t0 = time.time()
    model = load_muse(args.model, device)
    runner = MuseRunner(model)
    arms = [Arm(spec, device, runner.cfg.hidden_size, only=set(sites)) for spec in json.loads(Path(args.arms).read_text())]
    load_sec = time.time() - t0

    docs = []
    for item in args.sets.split(","):
        name, path = item.split("=", 1)
        tokens, offsets = load_set(Path(path))
        n_docs = len(offsets) - 1
        if args.max_docs:
            n_docs = min(n_docs, args.max_docs)
        for i in range(n_docs):
            if args.doc_parity == "even" and i % 2:
                continue
            if args.doc_parity == "odd" and not i % 2:
                continue
            if args.shard_by == "docs" and i % args.world != args.rank:
                continue
            ids = np.asarray(tokens[offsets[i]:offsets[i + 1]], dtype=np.int64)
            if len(ids) < 2 or ids[0] != BOS:
                raise ValueError(f"{name} doc {i}: must start with BOS and have >= 2 tokens")
            docs.append((name, i, ids))

    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed * 1000 + args.rank)
    set_names = sorted({d[0] for d in docs})
    fvu = {(s, a.name, c): fvu_accumulator(runner.cfg.hidden_size, device) for s in sites for a in arms if a.covers(s)
           for c in set_names}
    l0_hist = {}
    firing = {}
    n_tok_total = 0
    rows_f = open(out / f"docs_rank{args.rank}.jsonl", "w")
    t_eval = time.time()
    for batch in batches(docs, args.max_tokens, args.max_len):
        L = min(max(len(d[2]) for d in batch), args.max_len)
        ids = torch.full((len(batch), L), PAD, dtype=torch.long)
        lengths = torch.tensor([min(len(d), L) for _, _, d in batch])
        for j, (_, _, d) in enumerate(batch):
            ids[j, :lengths[j]] = torch.from_numpy(d[:lengths[j]])
        pos = torch.arange(L)[None]
        valid = (pos >= 1) & (pos < lengths[:, None])           # positions >= 1 of real tokens
        tvalid = valid & (pos + 1 < lengths[:, None])           # ...that also have a next token in the window
        ids, valid, tvalid = ids.to(device), valid.to(device), tvalid.to(device)
        targets = torch.roll(ids, -1, dims=1)
        ctx, caps, h = runner.clean(ids, set(sites))
        clean_logits = runner.logits(h)
        flat_valid = valid.reshape(-1)
        vidx = flat_valid.nonzero().squeeze(-1)
        cl = clean_logits.reshape(-1, clean_logits.shape[-1])[vidx]
        tg = targets.reshape(-1)[vidx]
        tv = tvalid.reshape(-1)[vidx]
        clean_ce = ce_rows(cl, tg) * tv
        doc_of_row = torch.arange(len(batch), device=device).repeat_interleave(L)[vidx]
        doc_rows = [((d[0], int(d[1])), (doc_of_row == j).nonzero().squeeze(-1)) for j, d in enumerate(batch)]
        set_rows = {c: torch.cat([r for (k, r) in doc_rows if k[0] == c]) for c in {d[0] for d in batch}}
        n_rows = int(vidx.numel())
        n_tok_total += n_rows
        per_doc = [{"set": d[0], "doc": int(d[1]), "n": 0, "n_ce": 0, "clean_ce": 0.0, "cells": {}} for d in batch]
        cnt = torch.bincount(doc_of_row, minlength=len(batch))
        cnt_ce = torch.bincount(doc_of_row, weights=tv.float(), minlength=len(batch))
        ce_sum = torch.bincount(doc_of_row, weights=clean_ce, minlength=len(batch))
        for j in range(len(batch)):
            per_doc[j]["n"], per_doc[j]["n_ce"], per_doc[j]["clean_ce"] = int(cnt[j]), int(cnt_ce[j]), float(ce_sum[j])
        for site in sites:
            x_full = caps[site]
            x = x_full.reshape(-1, x_full.shape[-1])[vidx]
            norms = x.float().norm(dim=-1)
            hi = norms > HI_NORM * norms.median()
            err_cache = {"doc_rows": doc_rows}
            for arm in arms:
                if not arm.covers(site):
                    continue
                x_hat, codes = arm.apply(x, site, err_cache, gen)
                err_cache[(site, arm.name)] = (x_hat - x.float()).norm(dim=-1)
                for c, rows in set_rows.items():
                    fvu_update(fvu[(site, arm.name, c)], x[rows], x_hat[rows])
                if codes is not None and args.firing:
                    nz = codes > 0
                    l0 = nz.sum(-1)
                    key = (site, arm.name)
                    l0_hist.setdefault(key, torch.zeros(L0_BINS, dtype=torch.long, device=device))
                    l0_hist[key] += torch.bincount(l0.clamp_max(L0_BINS - 1), minlength=L0_BINS)
                    firing.setdefault(key, torch.zeros(codes.shape[1], dtype=torch.long, device=device))
                    firing[key] += nz.sum(0)
                del codes
                spliced = x_full.clone().reshape(-1, x_full.shape[-1])
                spliced[vidx] = x_hat.to(x_full.dtype)
                logits = runner.from_site(spliced.reshape(x_full.shape), ctx, site)
                lg = logits.reshape(-1, logits.shape[-1])[vidx]
                kl = kl_rows(cl, lg)
                ce = ce_rows(lg, tg) * tv
                kl_sum = torch.bincount(doc_of_row, weights=kl, minlength=len(batch))
                ce_s = torch.bincount(doc_of_row, weights=ce, minlength=len(batch))
                hi_kl = torch.bincount(doc_of_row, weights=kl * hi, minlength=len(batch))
                hi_n = torch.bincount(doc_of_row, weights=hi.float(), minlength=len(batch))
                for j in range(len(batch)):
                    per_doc[j]["cells"][f"{site}|{arm.name}"] = [float(kl_sum[j]), float(ce_s[j]), float(hi_kl[j]),
                                                                  int(hi_n[j])]
                del logits, lg, spliced, x_hat
        for r in per_doc:
            rows_f.write(json.dumps(r) + "\n")
        rows_f.flush()
        del ctx, caps, h, clean_logits, cl
    rows_f.close()
    eval_sec = time.time() - t_eval
    torch.save({"fvu": {f"{s}|{a}|{c}": {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in acc.items()}
                        for (s, a, c), acc in fvu.items() if acc["n"] > 0},
                "l0_hist": {f"{s}|{a}": v.cpu() for (s, a), v in l0_hist.items()},
                "firing": {f"{s}|{a}": v.cpu() for (s, a), v in firing.items()},
                "n_tokens": n_tok_total, "shard_by": args.shard_by},
               out / f"stats_rank{args.rank}.pt")
    meta = {"rank": args.rank, "world": args.world, "docs": len(docs), "tokens_scored": n_tok_total,
            "sites": sites, "arms": [a.name for a in arms], "load_sec": round(load_sec, 1),
            "eval_sec": round(eval_sec, 1), "tokens_per_sec": round(n_tok_total / max(eval_sec, 1e-9), 1),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "max_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0}
    (out / f"meta_rank{args.rank}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
