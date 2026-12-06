"""Score saved raw explanations (evals/h_<tag>/raw) with all readers under several sanitizers; prints a compact table.
Usage: CUDA_VISIBLE_DEVICES=7 python3 compare.py tag1 tag2 ..."""
import sys, json, re
sys.path.insert(0, '/app/work')
from common import *
from safetensors import safe_open

tags = sys.argv[1:]
dev = torch.device('cuda', 0); torch.cuda.set_device(dev)
tok = load_tokenizer(); SEP = tok.encode('\n\n', add_special_tokens=False)
meta = json.load(open('/app/work/data/acts_meta.json'))
docs = {}
for l in open(WS / 'public/selected_documents.jsonl'):
    d = json.loads(l); docs[d['id']] = d['context_ids']
model = load_model(dev)
specs = {'sum8': 'sum8', 'para12': 'para12', 'gpt12': 'gpt12', 'both2': 'both2_8', 'both2p': 'both2_para12', 'recent': 'recent8'}
readers = {}
for name, d in specs.items():
    path = f'/app/work/ar/{d}/adapter.safetensors'
    if not Path(path).exists(): continue
    with safe_open(path, 'pt') as f: md = f.metadata()
    readers[name] = (build_ar(model, path, int(md['rank']), float(md['alpha']), int(md.get('layers', 8))), md)
from ridge_reader import RidgeReader
rr = RidgeReader('/app/work/ar/ridge16', dev)
QUOTE = re.compile(r'[“"‘\']([^”"’\']{1,80})[”"’\']')
WORD_RE = re.compile(r"[A-Za-z0-9À-ɏ]+(?:['’][A-Za-z]+)?")
STOP = set('the a an of in on at to for and or but with by from as is was are were be been it its that this which who whom his her their he she they after before into than then there these those not no also has have had'.split())


def recent_ids(i, k=64):
    m = meta[i]; ctx = docs[m['id']]; return ctx[max(1, m['pos'] - k + 1):m['pos'] + 1]


def ultra(t, i):
    last = {w.lower() for w in WORD_RE.findall(tok.decode(recent_ids(i, 8)))} - STOP
    t = QUOTE.sub('', t)
    t = WORD_RE.sub(lambda m: '' if m.group(0).lower() in last else m.group(0), t)
    return sanitize(t, tok.decode(recent_ids(i)), 2)[0]


def run(texts, idx, T):
    mean = T.mean(0, keepdim=True)
    f = lambda P: round(float(1 - (P - T).square().sum() / (T - mean).square().sum()), 4)
    out = {}
    for vname, fn in [('n3', lambda t, i: sanitize(t, tok.decode(recent_ids(i)), 3)[0]), ('ultra', ultra)]:
        ids = [tok.encode(fn(t, i), add_special_tokens=False)[:160] or [13] for t, i in zip(texts, idx)]
        res = {}
        for name, (rd, md) in readers.items():
            mode = md.get('mode', 'summary'); k = int(md.get('recent', 64))
            if mode == 'summary': inp = ids
            elif mode == 'recent': inp = [list(recent_ids(i, k)) for i in idx]
            elif mode == 'both2': inp = [s + SEP + list(recent_ids(i, k)) for s, i in zip(ids, idx)]
            else: inp = [list(recent_ids(i, k)) + SEP + s for s, i in zip(ids, idx)]
            res[name] = f(ar_predict(rd, inp))
        res['ridge'] = f(rr.predict(model, ids))
        out[vname] = res
    return out


for tag in tags:
    for kind in ['raw', 'para']:
        p = Path(f'/app/work/evals/h_{tag}/{kind}/rank0.pt')
        if not p.exists(): continue
        d = torch.load(p, weights_only=False)
        o = run(d['texts'], d['idx'], d['target'])
        for v, res in o.items():
            r = dict(res)
            if 'recent' in r:
                rec = r.pop('recent')
                for b in ['both2', 'both2p']:
                    if b in r: r[b + '_gain'] = round(r.pop(b) - rec, 4)
            print(f'{tag:12s} {kind:4s} {v:5s}', json.dumps(r), flush=True)
