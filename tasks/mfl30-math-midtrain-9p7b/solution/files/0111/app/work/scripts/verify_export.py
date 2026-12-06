#!/usr/bin/env python3
"""Check that the exported submission checkpoint holds exactly the tensors of the evaluated HF checkpoint (bit for bit),
that every tensor is finite float32, and report how far the weights moved from the base."""
import json, os, sys, torch
from safetensors import safe_open
def lazy(path):
    where = {}
    for fn in sorted(f for f in os.listdir(path) if f.endswith(".safetensors")):
        h = safe_open(os.path.join(path, fn), framework="pt", device="cpu")
        for k in h.keys():
            where[k] = h
    return where
sub, src, base = sys.argv[1], sys.argv[2], sys.argv[3]
A, B, C = lazy(sub), lazy(src), lazy(base)
assert set(A) == set(B) == set(C), (len(A), len(B), len(C))
neq, nonfin, d2, b2, same_as_base, n = [], [], 0.0, 0.0, 0, 0
for k in sorted(A):
    a, b, c = A[k].get_tensor(k), B[k].get_tensor(k), C[k].get_tensor(k)
    assert a.dtype == torch.float32 and a.shape == c.shape, (k, a.dtype, a.shape, c.shape)
    if not torch.equal(a, b): neq.append(k)
    if not torch.isfinite(a).all(): nonfin.append(k)
    if torch.equal(a, c): same_as_base += 1
    d2 += float((a.double() - c.double()).pow(2).sum()); b2 += float(c.double().pow(2).sum()); n += a.numel()
print(json.dumps({"tensors": len(A), "params": n, "not_equal_to_source": neq[:5], "n_not_equal": len(neq), "non_finite": nonfin[:5],
                  "tensors_identical_to_base": same_as_base, "rel_l2_distance_from_base": (d2 / b2) ** 0.5,
                  "config_same_as_base": open(os.path.join(sub, "config.json"), "rb").read() == open(os.path.join(base, "config.json"), "rb").read()}))
