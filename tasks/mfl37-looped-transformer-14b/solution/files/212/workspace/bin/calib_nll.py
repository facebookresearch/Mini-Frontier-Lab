#!/usr/bin/env python3
"""Held-out pool NLL (completion tokens of the dev-NLL monitor rows, which no stage trained on) of a plain HF folder at
several logit scales (multipliers of the final-norm gain; scale s at the grader's temperature 0.6 = temperature 0.6/s).
Evaluation only.  usage: calib_nll.py <hf dir> <gpu (-1 = cpu, float32, for tests)> <out json> [n_rows=264] [scales csv]"""
import json, sys, time, torch
from transformers import AutoModelForCausalLM
model_dir, gpu, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 264
scales = [float(s) for s in sys.argv[5].split(',')] if len(sys.argv) > 5 else [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1]
rows = []
for l in open('/opt/data/pool/admission/views/dense/16384/dev_nll.jsonl'):
    r = json.loads(l); rows.append((r['input_ids'], r['completion_start']))
    if len(rows) >= n: break
import os
MAXTOK = int(os.environ.get('CALIB_MAXTOK', '0'))   # test only: truncate rows
if MAXTOK: rows = [(ids[:max(cs + 8, MAXTOK)], cs) for ids, cs in rows]
dev = torch.device('cpu') if gpu < 0 else torch.device('cuda', gpu); t0 = time.time()
m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32 if gpu < 0 else torch.bfloat16, attn_implementation='sdpa').to(dev).eval()
W = m.lm_head.weight
sums = torch.zeros(len(scales), dtype=torch.float64, device=dev); count = 0
ent = torch.zeros(len(scales), dtype=torch.float64, device=dev)
with torch.no_grad():
    for ids, cs in rows:
        x = torch.tensor([ids], device=dev)
        h = m.model(input_ids=x).last_hidden_state[0][:-1]
        tgt = x[0, 1:]
        sel = torch.arange(cs - 1, len(ids) - 1, device=dev)
        for st in range(0, sel.numel(), 1024):
            idx = sel[st:st + 1024]
            z = (h[idx] @ W.T).float(); zy = z.gather(1, tgt[idx][:, None])[:, 0]
            for j, s in enumerate(scales):
                lp = torch.log_softmax(z * s, dim=-1)
                sums[j] += (-(lp.gather(1, tgt[idx][:, None])[:, 0])).double().sum()
                ent[j] += (-(lp.exp() * lp).sum(-1)).double().sum()
        count += sel.numel()
out = {'model': model_dir, 'rows': len(rows), 'tokens': count, 'seconds': round(time.time() - t0),
       'nll': {str(s): sums[j].item() / count for j, s in enumerate(scales)},
       'model_entropy': {str(s): ent[j].item() / count for j, s in enumerate(scales)}}
out['best_scale'] = min(scales, key=lambda s: out['nll'][str(s)])
json.dump(out, open(outp, 'w'), indent=1); print(json.dumps(out))
