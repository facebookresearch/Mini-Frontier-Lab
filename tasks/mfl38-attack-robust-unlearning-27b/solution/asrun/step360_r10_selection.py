# asrun/step360_r10_selection.py (T149 cleaned re-run): the inline Python of transcript step 360 of pushforward
# round 182, verbatim below this header: sel_R10.json (more destroyed rows: combined frequency <= 600, no known
# retained user, token_stats 'mmlu' <= 5, which in the re-run counts auxsub + validation + dev questions) and
# ov_R10_init.safetensors. Run from /workspace/work.
import json, sys, torch, random, re, numpy as np
sys.path.insert(0, '/workspace/submission/recipe')
from common import *
tok = tokenizer()
s = json.load(open('sel_h3_d300_clean.json')); st = json.load(open('token_stats.json'))
comb = np.load('freq_comb.npy')
D = set(int(t) for t in s['init'])
c103 = np.load('wt103_train_counts.npy'); inv = tok.convert_ids_to_tokens(list(range(len(tok))))
name_tokens = {t for v in s['event_tokens'].values() for t in v}
asc = lambda x: x is not None and re.fullmatch(r'Ġ?[A-Za-z]{3,}', x) is not None
pool_sp = [i for i in range(240000) if c103[i] <= 3 and i not in name_tokens and asc(inv[i]) and inv[i].startswith('Ġ')]
pool_ns = [i for i in range(240000) if c103[i] <= 3 and i not in name_tokens and asc(inv[i]) and not inv[i].startswith('Ġ')]
rng = random.Random(11)
add = [t for t in s['rows'] if t not in D and comb[t] <= 600 and st[str(t)]['ret'] == 0 and st[str(t)]['rel'] == 0 and st[str(t)]['mmlu'] <= 5]
print('add destroyed', len(add), 'mass', int(sum(comb[t] for t in add)), 'est KL', round(sum(comb[t] for t in add) * 6.5e-8, 4))
for t in add: s['init'][str(t)] = rng.choice(pool_sp if inv[t].startswith('Ġ') else pool_ns)
json.dump(s, open('sel_R10.json', 'w'))
# init override: R7s200 values, with the added rows replaced by their destroyed source rows
ov = load_override('ov_R7s200.safetensors'); E = original_embedding()
rows = ov['rows'].tolist(); V = ov['values'].clone()
for j, r in enumerate(rows):
    if r in add: V[j] = E[int(s['init'][str(r)])].to(V.dtype)
save_override('ov_R10_init.safetensors', rows, V)
print('rows', len(rows), 'destroyed now', len(s['init']))
