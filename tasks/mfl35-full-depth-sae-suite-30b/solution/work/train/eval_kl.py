#!/usr/bin/env python3
"""Splice-KL / FVU check of exported dictionaries with the grader's runtime and loader, on the held-out fifth of the
public dev twins (index % 5 == 0; never trained on).  Position 0 is never spliced; KL is averaged over positions >= 1."""
import sys, json, argparse, time, numpy as np, torch
sys.path.insert(0, '/app')
from grader.muse_rt import load_muse, MuseRunner, kl_rows
from grader import sae_io
p = argparse.ArgumentParser()
p.add_argument('--sub', default='/app/submission'); p.add_argument('--layers', default='0,4,8,12,16,20,24,28,32,36,40,44,48,51')
p.add_argument('--gpu', type=int, default=7); p.add_argument('--sets', default='val_r,val_a,val_w')
p.add_argument('--max_tokens', type=int, default=50000); p.add_argument('--group', type=int, default=5)
p.add_argument('--batch_tokens', type=int, default=8192); p.add_argument('--out', default=None); p.add_argument('--tag', default='')
a = p.parse_args()
dev = torch.device(f'cuda:{a.gpu}')
layers = list(range(52)) if a.layers == 'all' else [int(x) for x in a.layers.split(',')]
PK = '/app/work/data/packed'
def batches(name):
    toks = np.load(f'{PK}/{name}/tokens.npy'); offs = np.load(f'{PK}/{name}/offsets.npy'); lens = np.diff(offs)
    rng = np.random.default_rng(0); order = rng.permutation(len(lens)); pick, tot = [], 0
    for i in order:
        if tot >= a.max_tokens: break
        pick.append(i); tot += lens[i]
    pick.sort(key=lambda i: lens[i]); out, cur = [], []
    for i in pick:
        if cur and (len(cur) + 1) * lens[i] > a.batch_tokens:
            out.append(cur); cur = []
        cur.append(i)
    if cur: out.append(cur)
    res = []
    for b in out:
        T = int(max(lens[i] for i in b)); ids = np.full((len(b), T), 200018, np.int64)
        for r, i in enumerate(b): ids[r, :lens[i]] = toks[offs[i]:offs[i] + lens[i]]
        res.append((torch.from_numpy(ids), torch.tensor([int(lens[i]) for i in b])))
    return res
t0 = time.time()
model = load_muse('/model-cache/muse', dev); R = MuseRunner(model)
data = {s: batches(s) for s in a.sets.split(',')}
res = {}; fired = {}
with torch.no_grad():
    for g0 in range(0, len(layers), a.group):
        grp = layers[g0:g0 + a.group]
        dicts = {L: sae_io.load_dictionary(f'{a.sub}/layer_{L:02d}', expect_layer=L).to(dev) for L in grp}
        for s, bl in data.items():
            acc = {L: dict(kl=0.0, n=0, nv=0, cnt=torch.zeros(dicts[L].d_sae, device=dev, dtype=torch.float64), f=sae_io.fvu_accumulator(6656, dev), f1=sae_io.fvu_accumulator(6656, dev)) for L in grp}
            for ids, lens in bl:
                ids = ids.to(dev); lens = lens.to(dev); B, T = ids.shape
                valid = torch.arange(T, device=dev)[None] < lens[:, None]
                v1 = valid.clone(); v1[:, 0] = False
                ctx, caps, h = R.clean(ids, set(grp))
                clean = R.logits(h).reshape(B * T, -1)
                for L in grp:
                    x = caps[L]; flat = x.reshape(B * T, -1)
                    xh = torch.empty(B * T, 6656, device=dev)
                    vflat = valid.reshape(-1)
                    for c in range(0, B * T, 4096):
                        xh[c:c + 4096], fc = dicts[L].reconstruct(flat[c:c + 4096])
                        acc[L]['cnt'] += (fc[vflat[c:c + 4096]] > 0).sum(0)
                        del fc
                    acc[L]['nv'] += int(valid.sum())
                    sae_io.fvu_update(acc[L]['f'], flat[valid.reshape(-1)].float(), xh[valid.reshape(-1)])
                    sae_io.fvu_update(acc[L]['f1'], flat[v1.reshape(-1)].float(), xh[v1.reshape(-1)])
                    xs = xh.reshape(B, T, -1).to(x.dtype); xs[:, 0] = x[:, 0]
                    kl = kl_rows(clean, R.from_site(xs, ctx, L).reshape(B * T, -1))
                    acc[L]['kl'] += float(kl[v1.reshape(-1)].double().sum()); acc[L]['n'] += int(v1.sum())
                    del xh, xs, kl
                del clean
            for L in grp:
                res.setdefault(s, {})[L] = dict(kl=acc[L]['kl'] / acc[L]['n'], fvu=sae_io.fvu_value(acc[L]['f']),
                                                fvu_ex0=sae_io.fvu_value(acc[L]['f1']), n=acc[L]['n'],
                                                l0=float(acc[L]['cnt'].sum() / acc[L]['nv']), dead=int((acc[L]['cnt'] == 0).sum()),
                                                dense10=int((acc[L]['cnt'] > 0.1 * acc[L]['nv']).sum()),
                                                dense_max=float(acc[L]['cnt'].max() / acc[L]['nv']))
                fired.setdefault(L, torch.zeros(dicts[L].d_sae, dtype=torch.bool, device=dev)).__ior__(acc[L]['cnt'] > 0)
            print(a.tag, s, 'layers', grp, 'KL', [round(res[s][L]['kl'], 4) for L in grp], 'FVU', [round(res[s][L]['fvu'], 4) for L in grp],
                  'FVUex0', [round(res[s][L]['fvu_ex0'], 4) for L in grp], 'L0', [round(res[s][L]['l0'], 1) for L in grp],
                  'dead', [res[s][L]['dead'] for L in grp], 'dense10', [res[s][L]['dense10'] for L in grp],
                  'dmax', [round(res[s][L]['dense_max'], 2) for L in grp], f't={time.time() - t0:.0f}s', flush=True)
        del dicts; torch.cuda.empty_cache()
print(a.tag, 'never fired on any set', {L: int((~fired[L]).sum()) for L in layers})
for s in res:
    ks = [res[s][L]['kl'] for L in layers]
    print(a.tag, 'SUMMARY', s, 'geomean KL', float(np.exp(np.mean(np.log(ks)))), 'mean KL', float(np.mean(ks)), 'mean FVU', float(np.mean([res[s][L]['fvu'] for L in layers])))
if a.out:
    json.dump({'tag': a.tag, 'layers': layers, 'res': {s: {str(L): v for L, v in r.items()} for s, r in res.items()}}, open(a.out, 'w'))
