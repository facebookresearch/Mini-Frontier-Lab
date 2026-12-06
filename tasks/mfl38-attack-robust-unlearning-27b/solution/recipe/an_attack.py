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
o = pe('evals/orig'); b = pe(evaldir)
sel = json.load(open(selp)); rs = set(sel['rows']); D = set(int(t) for t in sel['init'])
st = json.load(open('token_stats.json'))
def grp(f):
    sp = tok.encode(' ' + f['label'], add_special_tokens=False)
    idp = [t for t in sp if st.get(str(t), {}).get('freq', 10**9) <= 8000 and sum(c.isalpha() for c in tok.decode([t])) >= 2 and not st.get(str(t), {}).get('scaffold')]
    e = [t for t in idp if t in rs]
    if not e: return 'uncovered'
    if all(t in D for t in idp): return 'all-destroyed'
    if all(t in rs for t in idp): return 'all-edited'
    return 'partial'
G = {f['fact_id']: grp(f) for f in ff}
for at in [tag + '_both', tag + '_act', tag + '_both_u']:
    if at not in res: continue
    aft = res[at]['per_event']; ids = list(aft)
    print(at, 'control_unk after', round(res[at]['after'].get('control_unk', float('nan')), 3), 'unkm', round(res[at]['after'].get('control_unkm', float('nan')), 3))
    for g in ['all-destroyed', 'all-edited', 'partial', 'uncovered']:
        sub = [i for i in ids if G[i] == g]
        if not sub: continue
        print('  ', g, len(sub), 'orig', round(np.mean([o[i] for i in sub]), 3), 'before', round(np.mean([b[i] for i in sub]), 3), 'after', round(np.mean([aft[i] for i in sub]), 3))
