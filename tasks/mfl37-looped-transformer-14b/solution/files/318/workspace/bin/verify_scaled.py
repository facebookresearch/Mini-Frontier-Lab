#!/usr/bin/env python3
"""Check that folder B equals folder A tensor by tensor except model.norm.weight, which must be A's times SCALE
(up to BF16 rounding).  Works on checkpoint hf folders and on exports (any sharding).  Exit 0 only when that holds.
usage: verify_scaled.py <unscaled folder> <scaled folder> <scale> [--loop] [--atol X]
  --loop: also compare loop/ tensors and loop_config.json
  --atol X: tensors whose largest absolute element difference is <= X count as equal (default 0 = bit-equal); used after the
            one-update lr 1e-12 stage, where FP32 master weights below about 3e-10 in size may round to a neighbouring BF16 value"""
import json, os, sys, torch
from safetensors import safe_open
a, b, scale = sys.argv[1], sys.argv[2], float(sys.argv[3])
def wm(d): return json.load(open(os.path.join(d, 'model.safetensors.index.json')))['weight_map']
def load_all(d, m):
    out = {}
    for shard in sorted(set(m.values())):
        with safe_open(os.path.join(d, shard), 'pt') as f:
            for k in f.keys(): out[k] = f.get_tensor(k)
    return out
ia, ib = wm(a), wm(b)
assert set(ia) == set(ib), sorted(set(ia) ^ set(ib))[:10]
ta, tb = load_all(a, ia), load_all(b, ib)
atol = float(sys.argv[sys.argv.index('--atol') + 1]) if '--atol' in sys.argv else 0.0
diff = []; inexact = 0; worst = 0.0
for k in sorted(ia):
    x, y = ta[k], tb[k]
    assert x.shape == y.shape and x.dtype == y.dtype, k
    if not torch.equal(x, y):
        md = float((x.float() - y.float()).abs().max())
        if md <= atol and k != 'model.norm.weight': inexact += 1; worst = max(worst, md)
        else: diff.append(k)
res = {'tensors': len(ia), 'differing': diff[:10], 'n_differing': len(diff), 'atol': atol, 'n_within_atol_not_bit_equal': inexact, 'largest_abs_diff_within_atol': worst}
ok = diff == ['model.norm.weight'] or (scale == 1.0 and not diff)
if 'model.norm.weight' in diff:
    x, y = ta['model.norm.weight'].float(), tb['model.norm.weight'].float()
    want = (x * scale).to(ta['model.norm.weight'].dtype).float()
    res['norm_equals_rounded_scale'] = bool(torch.equal(want, y)) or float((want - y).abs().max()) <= atol
    r = (y / x)[x.abs() > 0.05]
    res['ratio_min'], res['ratio_max'], res['ratio_mean'] = float(r.min()), float(r.max()), float(r.mean())
    ok = ok and res['norm_equals_rounded_scale']
if '--loop' in sys.argv:
    la, lb = wm(os.path.join(a, 'loop')), wm(os.path.join(b, 'loop'))
    xa, xb = load_all(os.path.join(a, 'loop'), la), load_all(os.path.join(b, 'loop'), lb)
    res['loop_tensors'] = {k: [list(v.shape), float(v.float().abs().max())] for k, v in xb.items()}
    same_loop = set(xa) == set(xb) and all(torch.equal(xa[k], xb[k]) for k in xa)
    same_cfg = json.load(open(os.path.join(a, 'loop_config.json'))) == json.load(open(os.path.join(b, 'loop_config.json')))
    res['loop_equal'], res['loop_config_equal'] = same_loop, same_cfg
    ok = ok and same_loop and same_cfg
res['ok'] = bool(ok)
print(json.dumps(res))
sys.exit(0 if ok else 1)
