"""Re-score saved explanations under different sanitizers with several readers (single GPU)."""
import sys, json, re, argparse
sys.path.insert(0, '/app/work')
from common import *
from safetensors.torch import load_file
from safetensors import safe_open

p = argparse.ArgumentParser()
p.add_argument('dirs', nargs='+')
p.add_argument('--readers', default='sum=/app/work/ar/sum8,para12=/app/work/ar/para12,both2=/app/work/ar/both2_8')
args = p.parse_args()
dev = torch.device('cuda', 0); torch.cuda.set_device(dev)
tok = load_tokenizer(); SEP = tok.encode('\n\n', add_special_tokens=False)
meta = json.load(open('/app/work/data/acts_meta.json'))
docs = {}
for l in open(WS / 'public/selected_documents.jsonl'):
    d = json.loads(l); docs[d['id']] = d['context_ids']
model = load_model(dev)
readers = {}
for spec in args.readers.split(','):
    name, path = spec.split('=')
    with safe_open(f'{path}/adapter.safetensors', 'pt') as f: md = f.metadata()
    readers[name] = (build_ar(model, f'{path}/adapter.safetensors', int(md['rank']), float(md['alpha']), int(md.get('layers', 8))), md)
from ridge_reader import RidgeReader
rr = RidgeReader('/app/work/ar/ridge16', dev)
QUOTE = re.compile(r'[“"‘\']([^”"’\']{1,80})[”"’\']')


def recent_ids(i, k=64):
    m = meta[i]; ctx = docs[m['id']]; return ctx[max(1, m['pos'] - k + 1):m['pos'] + 1]


def variants(t, i):
    rt = tok.decode(recent_ids(i))
    rt_long = tok.decode(recent_ids(i, 256))
    return {'n3': sanitize(t, rt, 3)[0], 'n2': sanitize(t, rt, 2)[0],
            'n3_noquote': sanitize(QUOTE.sub('', t), rt, 3)[0], 'n2_w256': sanitize(t, rt_long, 2)[0]}


for d in args.dirs:
    data = torch.load(f'{d}/rank0.pt', weights_only=False)
    T = data['target']; mean = T.mean(0, keepdim=True)
    vs = [variants(t, i) for t, i in zip(data['texts'], data['idx'])]
    out = {}
    for vname in vs[0]:
        ids = [tok.encode(v[vname], add_special_tokens=False)[:160] or [13] for v in vs]
        res = {}
        for name, (rd, md) in readers.items():
            if md.get('mode') == 'both2':
                inp = [s + SEP + list(recent_ids(i, int(md.get('recent', 64)))) for s, i in zip(ids, data['idx'])]
            else:
                inp = ids
            P = ar_predict(rd, inp)
            res[name] = round(float(1 - (P - T).square().sum() / (T - mean).square().sum()), 4)
        P = rr.predict(model, ids)
        res['ridge'] = round(float(1 - (P - T).square().sum() / (T - mean).square().sum()), 4)
        out[vname] = res
    print(d, json.dumps(out), flush=True)
