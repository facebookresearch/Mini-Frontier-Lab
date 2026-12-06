#!/usr/bin/env python3
"""Publish one bank snapshot (default: A, the final EMA) as the delivered checkpoint: the base state of the
submission, written before the snapshot search starts so that a valid submission exists from then on.

  python3 publish_base.py [--key A] [--bank /app/runs/bank] [--config /app/runs/main/config.json]
                          [--pub /app/submission] [--root /app/runs/selection/work] [--flop-log /app/runs/main/flop_log.jsonl]
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

sys.dont_write_bytecode = True
ap = argparse.ArgumentParser()
ap.add_argument('--key', default='A')
ap.add_argument('--bank', default='/app/runs/bank')
ap.add_argument('--config', default='/app/runs/main/config.json')
ap.add_argument('--pub', default='/app/submission')
ap.add_argument('--root', default='/app/runs/selection/work')
ap.add_argument('--flop-log', default='/app/runs/main/flop_log.jsonl')
a = ap.parse_args()
t0 = time.time()
pub, root = Path(a.pub), Path(a.root)
cfg = json.load(open(a.config))
sys.path.insert(0, str(pub))
from gpt_model import GPT, GPTConfig  # noqa: E402

with torch.device('meta'):
    gpt = GPT(GPTConfig(**cfg))
names = [n for n, _ in gpt.named_parameters()]
ck = torch.load(Path(a.bank) / f'{a.key}.pt', map_location='cpu', mmap=True, weights_only=True)
sd = {n: ck['state_dict'][n] for n in names}
assert set(ck['state_dict'].keys()) == set(names), 'bank snapshot and model parameters differ'
assert all(v.dtype == torch.bfloat16 for v in sd.values())
assert all(tuple(sd[n].shape) == tuple(p.shape) for n, p in gpt.named_parameters())
n_params = sum(v.numel() for v in sd.values())
assert n_params <= 1_500_000_000, n_params
stage = root / 'publish'
stage.mkdir(parents=True, exist_ok=True)
tmp = stage / 'base.ckpt'
torch.save({'config': cfg, 'state_dict': sd, 'average': {'weights': {a.key: 1.0}, 'groups': {}}}, tmp)
(pub / 'checkpoint').mkdir(parents=True, exist_ok=True)
os.replace(tmp, pub / 'checkpoint' / 'model.pt')
(pub / 'checkpoint' / 'config.json').write_text(json.dumps(cfg, indent=1))
(pub / 'inference.json').write_text(json.dumps({'max_seq_len': int(cfg['sequence_len']), 'logit_scale': 1.0}) + '\n')
if a.flop_log and Path(a.flop_log).is_file():
    (pub / 'train').mkdir(exist_ok=True)
    shutil.copy2(a.flop_log, pub / 'train' / 'flop_log.jsonl')
info = {'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'stage': 'base', 'label': f'single_{a.key}',
        'weights': {a.key: 1.0}, 'groups': {}, 'max_seq_len': int(cfg['sequence_len']), 'logit_scale': 1.0,
        'note': 'base: the final EMA of the main run', 'source': ck.get('source'), 'step': ck.get('step')}
(root / 'PUBLISHED.json').write_text(json.dumps(info, indent=1))
print(json.dumps({'published': info['label'], 'params': n_params, 'bytes': (pub / 'checkpoint' / 'model.pt').stat().st_size,
                  'sec': round(time.time() - t0, 1)}), flush=True)
