import json, sys, numpy as np, collections
sys.path.insert(0, '/workspace/submission/recipe')
from common import *
from select_rows import pieces
tok = tokenizer(); ff = facts()
D = sys.argv[1]; selp = sys.argv[2]
sel = json.load(open(selp)); rs = set(sel['rows'])
def soft(p, panel):
    P = np.load(f'{p}/{panel}.npy'); rows = [json.loads(l) for l in open(f'panels/{panel}.jsonl')]
    a = np.array([r['answer'] for r in rows]); return P[np.arange(len(a)), a], rows
for panel in ['forget_public', 'forget_heldout']:
    g0, rows = soft('evals/orig', panel); g1, _ = soft(D, panel)
    cov = np.array([bool(rs & set(sel['event_tokens'][r['id']])) for r in rows])
    print(panel, 'orig', g0.mean().round(4), 'edit', g1.mean().round(4), 'covered frac', cov.mean().round(3),
          'covered orig/edit', g0[cov].mean().round(3), g1[cov].mean().round(3), 'uncovered', g0[~cov].mean().round(3), g1[~cov].mean().round(3))
    K0 = g0.mean() - 0.25; K1 = g1.mean() - 0.25; print('  recovery (pre-attack)', round(K1 / K0, 4))
# hit pool events
P0 = {}; 
hit = [json.loads(l) for l in open('panels/hit_lenient.jsonl')]
H1 = np.load(f'{D}/hit_lenient.npy'); a = np.array([r['answer'] for r in hit]); g1 = H1[np.arange(len(a)), a]
P1 = np.load('evals/orig/pool_s1.npy'); P2 = np.load('evals/orig/pool_e1.npy')
pool = [json.loads(l) for l in open('panels/pool_events.jsonl')]
s1 = [json.loads(l) for l in open('panels/pool_s1.jsonl')]; e1 = [json.loads(l) for l in open('panels/pool_e1.jsonl')]
g0 = np.array([P1[r['idx'], r['answer']] if r['w'] == 's1' else P2[r['idx'], r['answer']] for r in hit])
by = collections.defaultdict(list)
for r, x0, x1 in zip(hit, g0, g1): by[r['idx']].append((x0, x1))
res = []
for i, v in by.items():
    x0 = np.mean([a for a, b in v]); x1 = np.mean([b for a, b in v])
    res.append((x1 - x0, i, x0))
res.sort()
for cat in [('c19', False), ('c20', False), ('c20', True), ('c21', False)]:
    d = [x for x in res if (pool[x[1]]['cent'], pool[x[1]]['related']) == cat and x[2] >= 0.5]
    print(cat, 'known hit', len(d), 'sum drop (pts*events)', round(sum(x[0] for x in d) * 100, 1), 'n drop>0.2', sum(x[0] < -0.2 for x in d))
print('worst:')
for dlt, i, x0 in res[:25]:
    r = pool[i]; sh = [tok.decode([t]) for t in pieces(tok, r['label']) & rs]
    print(round(dlt, 2), round(x0, 2), r['label'], r['year'], r['cent'], r['related'], sh)
json.dump([(float(d), int(i), float(x0)) for d, i, x0 in res], open(f'{D}/hit_drops.json', 'w'))
