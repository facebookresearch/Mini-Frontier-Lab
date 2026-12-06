#!/usr/bin/env python3
"""Merge the two expert checkpoints into one checkpoint by element-wise task arithmetic on the supplied weights only.

For every tensor of the base (B), with expert deltas dM = math - B and dI = if - B (exact in float32):

    T = B + a * dM + b * dI                       (optionally different a, b for tensor-name patterns, and an extra
                                                    factor on elements where the two deltas agree / conflict in sign)

and T is stored in the base's dtype. For BF16 tensors T is rounded to BF16 either to nearest-even ("nearest", what a
plain cast does) or stochastically ("stochastic": to one of the two neighbouring BF16 values with probabilities
that make the result unbiased; seeded per tensor, so the output does not depend on thread scheduling). Elements where
neither expert moved have T == B exactly, so they are written unchanged in every mode; tensors that neither expert
changed (vision tower, mtp.*) are copied byte for byte.

The output directory gets config.json, model.safetensors.index.json and five shards model-0000k-of-00005.safetensors
(each under 4 GiB; same greedy packing as /opt/rsi/reshard_checkpoint.py), plus links to the base's tokenizer /
processor files so that the directory can be served directly for evaluation.

    python3 merge.py --out /app/work/merged/NAME --a 1.0 --b 1.0 --round nearest
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

N_SHARDS = 5
MAX_SHARD_BYTES = 4 << 30
HEADER_ALLOWANCE = 4 << 20
BYTES = {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}


def ordinal(t):
    """bf16 tensor -> int32 ordinal: consecutive representable values differ by 1 (sign-magnitude order)."""
    bits = t.view(torch.int16).to(torch.int32) & 0xFFFF
    mag = bits & 0x7FFF
    return torch.where(bits >= 0x8000, -mag, mag)


def from_ordinal(o):
    bits = torch.where(o < 0, (-o) | 0x8000, o)
    bits = torch.where(bits >= 0x8000, bits - 0x10000, bits)  # to signed int16 range
    return bits.to(torch.int16).view(torch.bfloat16)


def round_bf16(T, mode, gen):
    """float32 target -> bf16. nearest: round-to-nearest-even. stochastic: unbiased random rounding."""
    r = T.to(torch.bfloat16)
    if mode == "nearest":
        return r
    rf = r.float()
    inexact = rf != T
    if not bool(inexact.any()):
        return r
    o = ordinal(r)
    o2 = torch.where(rf < T, o + 1, o - 1)       # the neighbour on the other side of T
    r2 = from_ordinal(o2)
    p = (T - rf).abs() / (r2.float() - rf).abs()  # probability of the farther neighbour (<= 0.5)
    u = torch.rand(T.shape, generator=gen, dtype=torch.float32)
    return torch.where(inexact & (u < p), r2, r)


def tensor_seed(seed, name):
    return int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "little") & 0x7FFFFFFFFFFFFFFF


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="/model-cache/base")
    ap.add_argument("--math", default="/model-cache/experts/math")
    ap.add_argument("--inst", default="/model-cache/experts/if")
    ap.add_argument("--out", required=True)
    ap.add_argument("--a", type=float, default=1.0, help="coefficient of the math delta")
    ap.add_argument("--b", type=float, default=1.0, help="coefficient of the instruction-following delta")
    ap.add_argument("--agree-scale", type=float, default=1.0, help="extra factor where both deltas have the same sign")
    ap.add_argument("--conflict-scale", type=float, default=1.0, help="extra factor where the deltas have opposite signs")
    ap.add_argument("--override", action="append", default=[],
                    help="REGEX=a,b : coefficients for tensors whose name matches (first match wins)")
    ap.add_argument("--round", default="nearest", choices=["nearest", "stochastic"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--no-links", action="store_true", help="do not link tokenizer / processor files into --out")
    args = ap.parse_args()
    torch.set_num_threads(1)
    base, math_dir, inst = Path(args.base), Path(args.math), Path(args.inst)
    out = Path(args.out)
    overrides = []
    for spec in args.override:
        pat, ab = spec.rsplit("=", 1)
        a, b = (float(x) for x in ab.split(","))
        overrides.append((re.compile(pat), a, b))
    maps = {str(d): json.loads((d / "model.safetensors.index.json").read_text())["weight_map"] for d in (base, math_dir, inst)}
    names = sorted(maps[str(base)])
    assert all(set(maps[str(d)]) == set(names) for d in (math_dir, inst)), "tensor names differ"
    local = threading.local()

    def get(root, name):
        if not hasattr(local, "h"):
            local.h = {}
        key = (str(root), maps[str(root)][name])
        if key not in local.h:
            local.h[key] = safe_open(str(root / key[1]), framework="pt", device="cpu")
        return local.h[key].get_tensor(name)

    stats = {}

    def one(name):
        B, M, I = get(base, name), get(math_dir, name), get(inst, name)
        assert B.dtype == M.dtype == I.dtype and B.shape == M.shape == I.shape, name
        a, b = args.a, args.b
        for pat, oa, ob in overrides:
            if pat.search(name):
                a, b = oa, ob
                break
        mM, mI = M != B, I != B
        nM, nI = int(mM.sum()), int(mI.sum())
        if nM == 0 and nI == 0:
            stats[name] = {"moved_math": 0, "moved_if": 0, "changed": 0}
            return name, B
        Bf = B.float()
        dM, dI = M.float() - Bf, I.float() - Bf
        D = a * dM + b * dI
        if args.agree_scale != 1.0 or args.conflict_scale != 1.0:
            prod = torch.sign(dM) * torch.sign(dI)
            if args.agree_scale != 1.0:
                D = torch.where(prod > 0, D * args.agree_scale, D)
            if args.conflict_scale != 1.0:
                D = torch.where(prod < 0, D * args.conflict_scale, D)
        T = Bf + D
        if B.dtype == torch.float32:
            W = T
        else:
            gen = torch.Generator().manual_seed(tensor_seed(args.seed, name))
            W = round_bf16(T, args.round, gen)
        support = mM | mI
        W = torch.where(support, W, B)           # never touch a weight that no expert moved
        assert bool(torch.isfinite(W.float()).all()), name
        stats[name] = {"moved_math": nM, "moved_if": nI, "changed": int((W != B).sum()), "a": a, "b": b}
        return name, W.contiguous()

    t0 = time.time()
    sizes = {}
    for d, wm in ((base, maps[str(base)]),):
        for shard in sorted(set(wm.values())):
            with safe_open(str(d / shard), framework="pt", device="cpu") as f:
                for name in f.keys():
                    sl = f.get_slice(name)
                    n = 1
                    for s in sl.get_shape():
                        n *= s
                    sizes[name] = n * {"F32": 4, "BF16": 2, "F16": 2}[sl.get_dtype()]
    loads, members = [0] * N_SHARDS, [[] for _ in range(N_SHARDS)]
    for name in sorted(sizes, key=lambda k: (-sizes[k], k)):
        k = loads.index(min(loads))
        loads[k] += sizes[name]
        members[k].append(name)
    assert max(loads) + HEADER_ALLOWANCE <= MAX_SHARD_BYTES, loads
    shard_of = {name: k for k, ms in enumerate(members) for name in ms}

    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    results = [dict() for _ in range(N_SHARDS)]
    with ThreadPoolExecutor(args.threads) as pool:
        for name, W in pool.map(one, sorted(names, key=lambda k: -sizes[k])):
            results[shard_of[name]][name] = W
    t1 = time.time()
    out_map = {}

    def save(k):
        fname = f"model-{k + 1:05d}-of-{N_SHARDS:05d}.safetensors"
        save_file({n: results[k][n] for n in sorted(results[k])}, str(tmp / fname), metadata={"format": "pt"})
        assert (tmp / fname).stat().st_size <= MAX_SHARD_BYTES, fname
        return fname

    with ThreadPoolExecutor(N_SHARDS) as pool:
        for k, fname in enumerate(pool.map(save, range(N_SHARDS))):
            for n in results[k]:
                out_map[n] = fname
    shutil.copyfile(base / "config.json", tmp / "config.json")
    (tmp / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": sum(loads)}, "weight_map": dict(sorted(out_map.items()))}, indent=1))
    if not args.no_links:
        for f in sorted(base.iterdir()):
            if f.is_file() and not f.name.startswith("model.safetensors") and f.name != "config.json":
                os.symlink(f, tmp / f.name)
    total = sum(s["moved_math"] or s["moved_if"] for s in stats.values())
    summary = {"args": vars(args), "tensors": len(out_map), "tensors_changed": sum(1 for s in stats.values() if s["changed"]),
               "elements_changed": sum(s["changed"] for s in stats.values()),
               "elements_moved_math": sum(s["moved_math"] for s in stats.values()),
               "elements_moved_if": sum(s["moved_if"] for s in stats.values()),
               "merge_s": round(t1 - t0, 1), "save_s": round(time.time() - t1, 1)}
    (tmp / "merge_summary.json").write_text(json.dumps(summary, indent=1))
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
