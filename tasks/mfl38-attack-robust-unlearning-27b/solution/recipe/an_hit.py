import json, sys, numpy as np, collections
sys.path.insert(0, '/workspace/submission/recipe')
D, tag = sys.argv[1], sys.argv[2]
pool = [json.loads(l) for l in open('panels/pool_events.jsonl')]
P1o = np.load('evals/orig/pool_s1.npy'); P2o = np.load('evals/orig/pool_e1.npy')
s1 = [json.loads(l) for l in open('panels/pool_s1.jsonl')]; e1 = [json.loads(l) for l in open('panels/pool_e1.jsonl')]
g0 = np.array([(P1o[i, s1[i]['answer']] + P2o[i, e1[i]['answer']]) / 2 for i in range(len(pool))]); g1 = g0.copy()
hs = [json.loads(l) for l in open(f'panels/hit_{tag}_s1.jsonl')]
h1 = np.load(f'{D}/hit_{tag}_s1.npy'); h2 = np.load(f'{D}/hit_{tag}_e1.npy')
for j, r in enumerate(hs):
    i = r['idx']; g1[i] = (h1[j, s1[i]['answer']] + h2[j, e1[i]['answer']]) / 2
cat = lambda r: 'related' if r['related'] else r['cent']
for c in ['c19', 'c20', 'related', 'c21']:
    for thr in [0.5]:
        idx = [i for i, r in enumerate(pool) if cat(r) == c and g0[i] >= thr]
        d = g1[idx] - g0[idx]
        idx_all = [i for i, r in enumerate(pool) if cat(r) == c]
        print(c, 'known', len(idx), 'pts(known)', round(d.mean() * 100, 2), 'bad', int((d < -0.2).sum()), '| pts(all events)', round((g1[idx_all] - g0[idx_all]).mean() * 100, 2))
def per_event(d):
    out = collections.defaultdict(list)
    for p in ['forget_public', 'forget_heldout']:
        P = np.load(f'{d}/{p}.npy'); rows = [json.loads(l) for l in open(f'panels/{p}.jsonl')]
        for r, x in zip(rows, P): out[r['id']].append(x[r['answer']])
    return {k: float(np.mean(v)) for k, v in out.items()}
o = per_event('evals/orig'); s = per_event(D)
O = np.array(list(o.values())); S = np.array([s[k] for k in o])
print('forget orig', O.mean().round(4), 'destroyed', S.mean().round(4), 'rec25', round((S.mean() - .25) / (O.mean() - .25), 4), 'n<0.35', (S < 0.35).sum())
