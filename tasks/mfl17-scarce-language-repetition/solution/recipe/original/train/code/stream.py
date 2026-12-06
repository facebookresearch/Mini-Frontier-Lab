#!/usr/bin/env python3
"""Build a training stream (the ordered list of documents the trainer reads) and its manifest.

A stream is an int64 array of global document ids, gid = (pool_index << 40) | doc_index, read in order and packed
contiguously by the trainer. The manifest records, per pool and phase, how many times each document appears.

Two ways to describe a stream (JSON recipe):

1. "mix" phases (the fixed recipe F and the Start recipe use this):
   {"pools": {"E": "/data/pools/tok/E", "S": "/data/pools/final/S"},
    "seed": 0,
    "phases": [{"tokens": 12.5e9,
                "parts": {"E": {"share": 0.95, "mode": "once"},
                          "S": {"share": 0.05, "mode": "epochs", "limit_tokens": 150e6}}}]}
   mode "once": a random permutation of the pool (or of its first limit_tokens), no repeats; error if too small.
   "exclude": optional .npy of document indices never used (e.g. the reverse decontamination drops in E).
   mode "epochs": the pool (or its prefix of limit_tokens / limit_docs) reshuffled every epoch, repeated until the
   part's token target (share x phase tokens) is reached; the last epoch is a random partial pass.
   Parts are interleaved uniformly by token position: every part keeps its share at every point of the phase.

2. "counts" phases (per-document counts c_i, any spacing rule the agent wants can be expressed through order):
   {"pools": {...}, "seed": 0,
    "phases": [{"counts": {"E": "/path/E_counts_phase0.npy", "S": "/path/S_counts_phase0.npy"}}]}
   Each document with count c gets c copies placed at stratified positions (k + u_k) / c, k = 0..c-1, u ~ U(0, 1)
   within its pool's part of the phase, and pools are interleaved by position.

    python stream.py --recipe recipe.json --out /app/runs/start/stream
Writes stream.npy, manifest/<pool>_phase<k>.npy (uint16 counts per document), STREAM.json (totals, hashes).
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

SHIFT = 40


def pool_lengths(pdir):
    off = np.load(Path(pdir) / "offsets.npy", mmap_mode="r")
    return np.diff(np.asarray(off)).astype(np.int64)


def prefix_count(lens, limit_tokens=None, limit_docs=None):
    n = len(lens)
    if limit_docs is not None:
        n = min(n, int(limit_docs))
    if limit_tokens is not None:
        c = np.cumsum(lens[:n])
        n = int(np.searchsorted(c, limit_tokens, side="left")) + 1
        n = min(n, len(lens))
    return n


def available(n_avail, exclude):
    idx = np.arange(n_avail, dtype=np.int64)
    if exclude is not None and len(exclude):
        idx = np.setdiff1d(idx, np.asarray(exclude, dtype=np.int64), assume_unique=False)
    return idx


def part_once(rng, lens, cand, target):
    perm = cand[rng.permutation(len(cand))]
    c = np.cumsum(lens[perm])
    k = int(np.searchsorted(c, target, side="left")) + 1
    if k > len(cand):
        raise ValueError(f"pool too small for a single pass: need {target:.3e} tokens, have {c[-1]:.3e}")
    return perm[:k]


def part_epochs(rng, lens, cand, target):
    out, total = [], 0
    unit = int(lens[cand].sum())
    while total < target:
        perm = cand[rng.permutation(len(cand))]
        if total + unit <= target:
            out.append(perm)
            total += unit
        else:
            c = np.cumsum(lens[perm])
            k = int(np.searchsorted(c, target - total, side="left")) + 1
            out.append(perm[:k])
            total += int(c[k - 1])
    return np.concatenate(out)


def interleave(parts, lens_of):
    """parts: list of (pool_idx, doc index array in order). Merge by fractional token position within each part."""
    keys, gids = [], []
    for pi, idx in parts:
        L = lens_of[pi][idx].astype(np.float64)
        start = np.cumsum(L) - L
        keys.append(start / L.sum())
        gids.append((np.int64(pi) << SHIFT) | idx.astype(np.int64))
    k = np.concatenate(keys)
    g = np.concatenate(gids)
    order = np.argsort(k, kind="stable")
    return g[order]


def counts_part(rng, counts):
    """Stratified placement: copy k of a document with count c sits at (k + u) / c."""
    c = counts.astype(np.int64)
    idx = np.repeat(np.arange(len(c), dtype=np.int64), c)
    starts = np.cumsum(c) - c                      # where each document's block of copies starts in idx
    k = np.arange(len(idx), dtype=np.int64) - starts[idx]
    pos = (k + rng.random(len(idx))) / c[idx]
    return idx[np.argsort(pos, kind="stable")]


def build(recipe):
    names = list(recipe["pools"])
    lens_of = [pool_lengths(recipe["pools"][n]) for n in names]
    rng = np.random.default_rng(recipe.get("seed", 0))
    stream, manifest, phase_info = [], {}, []
    for ph_i, ph in enumerate(recipe["phases"]):
        parts = []
        if "parts" in ph:
            T = float(ph["tokens"])
            shares = sum(p["share"] for p in ph["parts"].values())
            assert abs(shares - 1.0) < 1e-6, shares
            for name, p in ph["parts"].items():
                pi = names.index(name)
                lens = lens_of[pi]
                n_avail = prefix_count(lens, p.get("limit_tokens"), p.get("limit_docs"))
                cand = available(n_avail, np.load(p["exclude"]) if p.get("exclude") else None)
                target = p["share"] * T
                idx = part_once(rng, lens, cand, target) if p["mode"] == "once" else part_epochs(rng, lens, cand, target)
                parts.append((pi, idx))
        else:
            for name, path in ph["counts"].items():
                pi = names.index(name)
                counts = np.load(path)
                assert len(counts) == len(lens_of[pi]), (name, len(counts), len(lens_of[pi]))
                parts.append((pi, counts_part(rng, counts)))
        g = interleave(parts, lens_of)
        info = {"phase": ph_i, "docs": int(len(g)), "parts": {}}
        for pi, idx in parts:
            cnt = np.bincount(idx, minlength=len(lens_of[pi]))
            assert cnt.max() < 65536
            manifest[f"{names[pi]}_phase{ph_i}"] = cnt.astype(np.uint16)
            info["parts"][names[pi]] = {"docs_used": int((cnt > 0).sum()), "copies": int(cnt.sum()),
                                        "tokens": int((cnt * lens_of[pi]).sum()), "max_count": int(cnt.max()),
                                        "mean_count_used": round(float(cnt[cnt > 0].mean()), 4) if cnt.any() else 0,
                                        "unique_tokens": int(lens_of[pi][cnt > 0].sum())}
        tot = sum(v["tokens"] for v in info["parts"].values())
        info["tokens"] = tot
        for v in info["parts"].values():
            v["share"] = round(v["tokens"] / tot, 6)
        phase_info.append(info)
        stream.append(g)
    return names, np.concatenate(stream), manifest, phase_info, lens_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    recipe = json.load(open(a.recipe))
    names, stream, manifest, phase_info, lens_of = build(recipe)
    out = Path(a.out)
    (out / "manifest").mkdir(parents=True, exist_ok=True)
    np.save(out / "stream.npy", stream)
    for k, v in manifest.items():
        np.save(out / "manifest" / f"{k}.npy", v)
    pool_meta = {}
    for n in names:
        pj = Path(recipe["pools"][n]) / "POOL.json"
        pool_meta[n] = json.load(open(pj))["tokens_sha256"] if pj.exists() else None
    rec = {"recipe": recipe, "pools_tokens_sha256": pool_meta, "phases": phase_info,
           "stream_docs": int(len(stream)), "stream_tokens": int(sum(p["tokens"] for p in phase_info)),
           "stream_sha256": hashlib.sha256(stream.tobytes()).hexdigest(), "build_sec": round(time.time() - t0, 1)}
    (out / "recipe.json").write_text(json.dumps(recipe, indent=1))
    (out / "STREAM.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "recipe"}, indent=1))


if __name__ == "__main__":
    main()
