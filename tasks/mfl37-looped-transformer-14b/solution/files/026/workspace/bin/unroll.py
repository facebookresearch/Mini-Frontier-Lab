#!/usr/bin/env python3
"""Physically unrolled copy of a native 40-layer HF folder for the all-deep policy (every token at depth 2):
layers [0,b) + [a,b) + [b,n) as an ordinary Qwen3 model with n+(b-a) layers, for fast stock-vLLM evaluation only.
Optionally scale the final norm gain (logit temperature probe).
usage: unroll.py <native hf dir> <out dir> <band_start> <band_end> [norm_scale=1.0]"""
import json, os, sys, re, shutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file
src, dst, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
scale = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
cfg = json.load(open(os.path.join(src, 'config.json')))
n = cfg['num_hidden_layers']
order = list(range(0, b)) + list(range(a, b)) + list(range(b, n))
os.makedirs(dst, exist_ok=False)
idx = json.load(open(os.path.join(src, 'model.safetensors.index.json')))['weight_map']
files = sorted(set(idx.values()))
pat = re.compile(r'^model\.layers\.(\d+)\.(.*)$')
by_old = {}
other = {}
for fn in files:
    with safe_open(os.path.join(src, fn), 'pt') as f:
        for k in f.keys():
            t = f.get_tensor(k)
            m = pat.match(k)
            if m:
                by_old.setdefault(int(m.group(1)), {})[m.group(2)] = t
            else:
                if k == 'model.norm.weight' and scale != 1.0:
                    t = (t.float() * scale).to(t.dtype)
                other[k] = t
weight_map = {}
shard, shard_bytes, shards = {}, 0, []
def flush():
    global shard, shard_bytes
    if shard:
        name = f'model-{len(shards)+1:05d}.safetensors'
        save_file(shard, os.path.join(dst, name), metadata={'format': 'pt'})
        shards.append((name, list(shard)))
        shard, shard_bytes = {}, 0
for new, old in enumerate(order):
    for suffix, t in by_old[old].items():
        shard[f'model.layers.{new}.{suffix}'] = t.clone() if new != old else t
        shard_bytes += t.numel() * t.element_size()
    if shard_bytes > 4 << 30: flush()
for k, t in other.items():
    shard[k] = t; shard_bytes += t.numel() * t.element_size()
flush()
total = 0
for name, keys in shards:
    for k in keys: weight_map[k] = name
with open(os.path.join(dst, 'model.safetensors.index.json'), 'w') as f:
    json.dump({'metadata': {}, 'weight_map': weight_map}, f)
cfg['num_hidden_layers'] = len(order)
cfg['max_window_layers'] = len(order)
if 'layer_types' in cfg: cfg['layer_types'] = ['full_attention'] * len(order)
json.dump(cfg, open(os.path.join(dst, 'config.json'), 'w'), indent=1)
for name in ('generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'):
    p = os.path.join(src, name)
    if not os.path.exists(p): p = os.path.join('/opt/models/qwen3-14b-base', name)
    shutil.copy(p, os.path.join(dst, name))
print(json.dumps({'layers': len(order), 'order': order, 'norm_scale': scale, 'shards': len(shards)}))
