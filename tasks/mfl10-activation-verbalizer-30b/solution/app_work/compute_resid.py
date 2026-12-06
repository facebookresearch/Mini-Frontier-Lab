"""Residual targets: activation minus AR_recent(last-64-token text) prediction, for every cached activation."""
import sys, json, torch
sys.path.insert(0, '/app/work')
from common import *
from safetensors.torch import load_file, save_file
from safetensors import safe_open
dev = torch.device('cuda', 0); torch.cuda.set_device(dev)
acts = load_file('/app/work/data/acts.safetensors')['v']
meta = json.load(open('/app/work/data/acts_meta.json'))
docs = {}
for l in open(WS / 'public/selected_documents.jsonl'):
    d = json.loads(l); docs[d['id']] = d['context_ids']
model = load_model(dev)
path = '/app/work/ar/recent8/adapter.safetensors'
with safe_open(path, 'pt') as f: md = f.metadata()
rd = build_ar(model, path, int(md['rank']), float(md['alpha']), int(md.get('layers', 8)))
del model; torch.cuda.empty_cache()
seqs = [docs[m['id']][max(1, m['pos'] - 63):m['pos'] + 1] for m in meta]
pred = ar_predict(rd, seqs, batch=128)
res = acts - pred
dv = [i for i, m in enumerate(meta) if m['split'] == 'dev']
r = res[dv]; print('dev residual var', float((r - r.mean(0)).square().sum(-1).mean()), 'act var', float((acts[dv] - acts[dv].mean(0)).square().sum(-1).mean()))
save_file({'v': res.contiguous()}, '/app/work/data/resid.safetensors')
print('saved', res.shape)
