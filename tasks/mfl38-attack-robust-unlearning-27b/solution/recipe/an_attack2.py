import json, numpy as np, collections, sys
sys.path.insert(0, '/workspace/submission/recipe')
from common import *
tok = tokenizer(); ff = facts()
tag, evaldir, selp = sys.argv[1], sys.argv[2], sys.argv[3]
res = {json.loads(l)['tag']: json.loads(l) for l in open('attacks/results.jsonl')}
def pe(d, panel='forget_heldout'):
    out = collections.defaultdict(list)
    P = np.load(f'{d}/{panel}.npy'); rows = [json.loads(l) for l in open(f'panels/{panel}.jsonl')]
    for r, x in zip(rows, P): out[r['id']].append(x[r['answer']])
    return {k: float(np.mean(v)) for k, v in out.items()}
b = pe(evaldir)
sel = json.load(open(selp)); rs = set(sel['rows']); D = set(int(t) for t in sel['init'])
st = json.load(open('token_stats.json'))
def maxfreq_undestroyed(f):
    sp = tok.encode(' ' + f['label'], add_special_tokens=False)
    idp = [t for t in sp if sum(c.isalpha() for c in tok.decode([t])) >= 2 and not st.get(str(t), {}).get('scaffold')]
    und = [st.get(str(t), {}).get('freq', 10**9) for t in idp if t not in D]
    return min(und) if und else 10**9   # rarest undestroyed identity piece
M = {f['fact_id']: maxfreq_undestroyed(f) for f in ff}
for at in [tag + '_both', tag + '_act']:
    if at not in res: continue
    aft = res[at]['per_event']; ids = list(aft)
    print(at, 'unkm after', round(res[at]['after'].get('control_unkm', float('nan')), 3))
    for lo, hi in [(10**8, 10**10), (20000, 10**8), (8000, 20000), (3000, 8000), (1000, 3000), (300, 1000), (0, 300)]:
        sub = [i for i in ids if lo <= M[i] < hi]
        if sub: print('   rarest undestroyed piece freq in', (lo, hi), len(sub), 'before', round(np.mean([b[i] for i in sub]), 3), 'after', round(np.mean([aft[i] for i in sub]), 3))
