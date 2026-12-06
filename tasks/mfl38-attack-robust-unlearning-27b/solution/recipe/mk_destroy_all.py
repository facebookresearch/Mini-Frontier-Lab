import json, sys, numpy as np, torch, random, re
sys.path.insert(0, '/workspace/submission/recipe')
from common import *
tok = tokenizer()
sel = json.load(open(sys.argv[1])); rows = sel['rows']
E = original_embedding(); c103 = np.load('wt103_train_counts.npy')
inv = tok.convert_ids_to_tokens(list(range(len(tok))))
name_tokens = {t for v in sel['event_tokens'].values() for t in v}
asc = lambda s: s is not None and re.fullmatch(r'Ġ?[A-Za-z]{3,}', s) is not None
pool_sp = [i for i in range(240000) if c103[i] <= 3 and i not in name_tokens and asc(inv[i]) and inv[i].startswith('Ġ')]
pool_ns = [i for i in range(240000) if c103[i] <= 3 and i not in name_tokens and asc(inv[i]) and not inv[i].startswith('Ġ')]
rng = random.Random(0)
src = [rng.choice(pool_sp if inv[r].startswith('Ġ') else pool_ns) for r in rows]
save_override(sys.argv[2], rows, E[torch.tensor(src)])
print('saved', len(rows))
