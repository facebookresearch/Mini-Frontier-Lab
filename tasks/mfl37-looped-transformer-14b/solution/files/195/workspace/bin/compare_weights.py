#!/usr/bin/env python3
"""Tensor-by-tensor comparison of two HF folders (same keys); reports max abs difference."""
import json, os, sys
import torch
from safetensors import safe_open
a, b = sys.argv[1], sys.argv[2]
def tensors(d):
    ix = json.load(open(os.path.join(d, 'model.safetensors.index.json')))['weight_map']
    return ix
ia, ib = tensors(a), tensors(b)
assert set(ia) == set(ib), set(ia) ^ set(ib)
worst, nd = 0.0, 0
for k in sorted(ia):
    with safe_open(os.path.join(a, ia[k]), 'pt') as f: x = f.get_tensor(k)
    with safe_open(os.path.join(b, ib[k]), 'pt') as f: y = f.get_tensor(k)
    assert x.shape == y.shape and x.dtype == y.dtype, k
    d = (x.float() - y.float()).abs().max().item()
    if d > 0: nd += 1
    worst = max(worst, d)
print(json.dumps({'tensors': len(ia), 'tensors_differing': nd, 'max_abs_diff': worst}))
