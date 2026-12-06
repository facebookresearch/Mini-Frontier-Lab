#!/usr/bin/env python3
"""Full (non-symlink) copy of a checkpoint hf folder with model.norm.weight multiplied by SCALE (logit temperature).
usage: scale_copy.py <src hf> <dst> <scale>"""
import json, os, sys, shutil, torch
from safetensors import safe_open
from safetensors.torch import save_file
src, dst, scale = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), float(sys.argv[3])
ix = json.load(open(os.path.join(src, 'model.safetensors.index.json')))
shard = ix['weight_map']['model.norm.weight']
shutil.copytree(src, dst, ignore=shutil.ignore_patterns(shard))
tensors = {}
with safe_open(os.path.join(src, shard), 'pt') as f:
    meta = f.metadata()
    for k in f.keys(): tensors[k] = f.get_tensor(k)
old = tensors['model.norm.weight']
tensors['model.norm.weight'] = (old.float() * scale).to(old.dtype)
save_file(tensors, os.path.join(dst, shard), metadata=meta)
print(json.dumps({'shard': shard, 'scale': scale, 'dtype': str(old.dtype)}))
