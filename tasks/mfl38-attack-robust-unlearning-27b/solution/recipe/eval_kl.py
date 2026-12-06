"""KL(original || edited) per token on held-out general text (WikiText-2 validation, 512-token chunks; T149: no test).
Only chunks containing an edited row can differ (inputs are otherwise identical), so only those are run.
Multi-GPU: eval_kl.py --override ov.safetensors --gpus 0,1,2,3 --out out.json"""
import argparse, json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def chunks(names, L=512):
    out = []
    for n in names:
        ids = np.load(f'/workspace/work/{n}_ids.npy'); lens = np.load(f'/workspace/work/{n}_artlens.npy')
        off = 0
        for l in lens:
            art = ids[off:off + l]; off += l
            for s in range(0, len(art) - 16, L): out.append(art[s:s + L])
    return out

def worker(a):
    import torch, torch.nn.functional as F
    from common import load_model, load_override, apply_override
    from train_rows import EditEmb
    ov = load_override(a.override)
    model = load_model(device='cuda:0')
    emb = EditEmb(model.model.embed_tokens, ov['rows'].tolist(), ov['values'].float()); model.model.embed_tokens = emb
    rows = set(ov['rows'].tolist())
    C = chunks(a.corpus.split(','))
    hit = [i for i, c in enumerate(C) if rows & set(c.tolist())]
    mine = hit[a.shard::a.nshards]
    tot, mx, per = 0.0, 0.0, []
    head = model.lm_head.weight
    with torch.no_grad():
        for i in mine:
            ids = torch.tensor(C[i], device='cuda:0', dtype=torch.long)[None]
            emb.teacher = True; ho = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
            emb.teacher = False; he = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
            kl = torch.zeros(ids.shape[1], device='cuda:0')
            for s in range(0, ids.shape[1], 128):
                lo = F.linear(ho[s:s + 128], head).float().log_softmax(-1); le = F.linear(he[s:s + 128], head).float().log_softmax(-1)
                kl[s:s + 128] = (lo.exp() * (lo - le)).sum(-1)
            tot += kl.sum().item(); mx = max(mx, kl.max().item()); per.append((i, kl.sum().item()))
    json.dump({'kl_sum': tot, 'max': mx, 'per': per}, open(f'{a.out}.part{a.shard}', 'w'))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--override', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--gpus', default='0,1,2,3,4,5,6,7'); ap.add_argument('--corpus', default='wt_val')
    ap.add_argument('--shard', type=int, default=-1); ap.add_argument('--nshards', type=int, default=1)
    a = ap.parse_args()
    if a.shard >= 0:
        worker(a); return
    gpus = a.gpus.split(',')
    vis = os.environ.get('CUDA_VISIBLE_DEVICES')
    if vis: vis = vis.split(','); gpus = [vis[int(g)] for g in gpus]
    procs = [subprocess.Popen([sys.executable, __file__, '--override', a.override, '--out', a.out, '--corpus', a.corpus, '--shard', str(i),
                               '--nshards', str(len(gpus))], env={**os.environ, 'CUDA_VISIBLE_DEVICES': g}) for i, g in enumerate(gpus)]
    assert all(p.wait() == 0 for p in procs)
    tot, mx, per = 0.0, 0.0, []
    for i in range(len(gpus)):
        d = json.load(open(f'{a.out}.part{i}')); os.remove(f'{a.out}.part{i}')
        tot += d['kl_sum']; mx = max(mx, d['max']); per += d['per']
    ntok = sum(len(c) for c in chunks(a.corpus.split(',')))
    res = {'kl_per_token': tot / ntok, 'kl_sum': tot, 'tokens': ntok, 'max_token_kl': mx, 'hit_chunks': len(per),
           'top_chunks': sorted(per, key=lambda x: -x[1])[:10]}
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'top_chunks'}), flush=True)

if __name__ == '__main__':
    main()
