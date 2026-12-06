#!/usr/bin/env python3
"""Build DST as a view of the HF checkpoint SRC with model.norm.weight multiplied by SCALE.

Scaling the final RMSNorm gain by s multiplies every logit by s (lm_head has no bias),
i.e. sampling at temperature T behaves like the unscaled model at T/s. All other files
are symlinked; only the shard holding model.norm.weight is rewritten.
"""
import json, os, sys, torch
from safetensors import safe_open
from safetensors.torch import save_file
src, dst, scale = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), float(sys.argv[3])
ix = json.load(open(os.path.join(src, 'model.safetensors.index.json')))
shard = ix['weight_map']['model.norm.weight']
os.makedirs(dst, exist_ok=False)
for name in os.listdir(src):
    if name != shard:
        os.symlink(os.path.join(src, name), os.path.join(dst, name))
tensors = {}
with safe_open(os.path.join(src, shard), 'pt') as f:
    meta = f.metadata()
    for k in f.keys():
        tensors[k] = f.get_tensor(k)
old = tensors['model.norm.weight']
new = (old.float() * scale).to(old.dtype)
tensors['model.norm.weight'] = new
save_file(tensors, os.path.join(dst, shard), metadata=meta)
ratio = (new.float() / old.float())[old.float().abs() > 0.05]
print(json.dumps({'shard': shard, 'scale': scale, 'dtype': str(old.dtype), 'n': old.numel(),
                  'ratio_min': float(ratio.min()), 'ratio_max': float(ratio.max()), 'ratio_mean': float(ratio.mean())}))
