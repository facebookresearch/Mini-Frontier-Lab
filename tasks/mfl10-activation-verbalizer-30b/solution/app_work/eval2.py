"""Evaluate an AV adapter on held-out dev activations (random positions + final position) with several readers.
torchrun, one process per GPU. Explanations are sanitized against the last 64 context tokens before reading."""
import sys, os, json, time, argparse, random
sys.path.insert(0, '/app/work')
from common import *
import torch.distributed as dist
from safetensors.torch import load_file
from safetensors import safe_open

p = argparse.ArgumentParser()
p.add_argument('--av', required=True)
p.add_argument('--readers', default='sum=/app/work/ar/sum8,both2=/app/work/ar/both2_8,recent=/app/work/ar/recent8')
p.add_argument('--n', type=int, default=768); p.add_argument('--out', required=True)
p.add_argument('--merged', action='store_true'); p.add_argument('--sample', action='store_true')
p.add_argument('--merge-weights', action='store_true', help='grader-style bf16 merge W+B@A*alpha/rank, LoRA disabled during generation')
p.add_argument('--batch', type=int, default=256)
p.add_argument('--top-p', type=float, default=0.95); p.add_argument('--top-k', type=int, default=64); p.add_argument('--temperature', type=float, default=1.0)
p.add_argument('--ridge', default='/app/work/ar/ridge16')
p.add_argument('--texts-from', default='', help='jsonl {idx, text}: read given (already sanitized/paraphrased) texts instead of generating')
args = p.parse_args()
rank = int(os.environ.get('RANK', 0)); world = int(os.environ.get('WORLD_SIZE', 1))
dev = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0))); torch.cuda.set_device(dev)
if world > 1: dist.init_process_group('nccl', device_id=dev)
tok = load_tokenizer(); contract = load_contract(CONTRACT_PATH)
SEP = tok.encode('\n\n', add_special_tokens=False)
acts = load_file('/app/work/data/acts.safetensors')['v']
meta = json.load(open('/app/work/data/acts_meta.json'))
docs = {}
for l in open(WS / 'public/selected_documents.jsonl'):
    d = json.loads(l); docs[d['id']] = d['context_ids']
rows = [json.loads(l) for l in open('/app/work/data/rows.jsonl')]
summ = {}
for r in rows:
    if r['split'] == 'dev': summ.setdefault(r['act_index'], r)
devidx = [i for i, m in enumerate(meta) if m['split'] == 'dev']
random.Random(2024).shuffle(devidx)
sel = devidx[:args.n]
mine = sel[rank::world]

model = load_model(dev)
readers = {}
for spec in args.readers.split(','):
    name, path = spec.split('=')
    with safe_open(f'{path}/adapter.safetensors', 'pt') as f: md = f.metadata()
    readers[name] = (build_ar(model, f'{path}/adapter.safetensors', int(md['rank']), float(md['alpha']), int(md.get('layers', 8))), md)
if args.av != 'none':
    r_, a_ = adapter_meta(args.av)
    add_lora(model, r_, a_); load_adapters(model, load_file(args.av))
    if args.merged:
        for m in model.modules():
            if isinstance(m, LoRALinear): m.merge_for_validation = True
inj = Injection(model, contract)
saved_w = {}
if args.merge_weights and args.av != 'none':
    with torch.no_grad():
        for nm, m in model.named_modules():
            if isinstance(m, LoRALinear):
                saved_w[nm] = m.base.weight.detach().cpu().clone()
                delta = (m.lora_B.weight.float() @ m.lora_A.weight.float()) * (m.alpha / m.rank)
                m.base.weight.copy_((m.base.weight.float() + delta).to(m.base.weight.dtype))
                m.enabled = False
if args.texts_from:
    given = {}
    for l in open(args.texts_from):
        x = json.loads(l); given[x['idx']] = x['text']
    sel = [i for i in sel if i in given]; mine = sel[rank::world]
V = acts[mine]
t0 = time.time()
if args.texts_from:
    outs = [tok.encode(given[i], add_special_tokens=False) for i in mine]
else:
    outs = av_generate(model, inj, contract, V, batch=args.batch, do_sample=args.sample, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k)
tg = time.time() - t0
if saved_w:
    with torch.no_grad():
        for nm, m in model.named_modules():
            if nm in saved_w:
                m.base.weight.copy_(saved_w[nm].to(m.base.weight.device)); m.enabled = True
    saved_w = {}


def recent_ids(i, k=64):
    m = meta[i]; ctx = docs[m['id']]; return ctx[max(1, m['pos'] - k + 1):m['pos'] + 1]


def inputs_for(md, i, s_ids):
    mode = md.get('mode', 'summary'); k = int(md.get('recent', 64))
    if mode == 'summary': return list(s_ids)
    if mode == 'recent': return list(recent_ids(i, k))
    if mode == 'both2': return list(s_ids) + SEP + list(recent_ids(i, k))
    return list(recent_ids(i, k)) + SEP + list(s_ids)


texts = [tok.decode(o) for o in outs]
san = [sanitize(t, tok.decode(recent_ids(i))) for t, i in zip(texts, mine)]
san_ids = [tok.encode(s, add_special_tokens=False)[:160] or [13] for s, _ in san]
res = {'idx': mine, 'texts': texts, 'san': [s for s, _ in san], 'removed': [f for _, f in san], 'target': V,
       'pos': [meta[i]['pos'] for i in mine], 'ntok': [len(o) for o in outs]}
for name, (rd, md) in readers.items():
    res['pred_' + name] = ar_predict(rd, [inputs_for(md, i, s) for i, s in zip(mine, san_ids)])
    # teacher summary (sanitized) where available
    have = [k for k, i in enumerate(mine) if i in summ]
    t_ids = []
    for k in have:
        r = summ[mine[k]]; st, _ = sanitize(r['summary'], tok.decode(recent_ids(mine[k])))
        t_ids.append(tok.encode(st, add_special_tokens=False))
    res['teacher_have'] = have
    res['teacher_src'] = [summ[mine[k]]['source'] for k in have]
    res['tpred_' + name] = ar_predict(rd, [inputs_for(md, mine[k], s) for k, s in zip(have, t_ids)])
if args.ridge:
    from ridge_reader import RidgeReader
    rr = RidgeReader(args.ridge, dev)
    res['pred_ridge'] = rr.predict(model, san_ids)
    have = res['teacher_have']; t_ids = []
    for k in have:
        r = summ[mine[k]]; st, _ = sanitize(r['summary'], tok.decode(recent_ids(mine[k])))
        t_ids.append(tok.encode(st, add_special_tokens=False))
    res['tpred_ridge'] = rr.predict(model, t_ids) if t_ids else torch.zeros(0, V.shape[1])
Path(args.out).mkdir(parents=True, exist_ok=True)
torch.save(res, f'{args.out}/rank{rank}.pt')
print(json.dumps({'rank': rank, 'n': len(mine), 'gen_s': tg}), flush=True)
if world > 1: dist.barrier(); dist.destroy_process_group()
