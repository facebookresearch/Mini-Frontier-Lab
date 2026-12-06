# asrun/step197_freq_comb.py (T149 cleaned re-run): the first part of the inline Python of transcript step 197 of
# pushforward round 182, verbatim below this header: freq_comb.npy with the C4 scale hard-coded as run
# (123.64e6 / 42.96e6; the later freq_comb.py uses the exact ratio, up to 3.3e-5 apart). Its second part, which only
# printed diagnostics about two selections outside the delivered lineage, is left out. Run from /workspace/work.
import json, sys, numpy as np
sys.path.insert(0, '/workspace/submission/recipe')
from common import *
tok = tokenizer()
vocab = tok.get_vocab(); inv = tok.convert_ids_to_tokens(list(range(len(tok))))
c103 = np.load('wt103_train_counts.npy'); c4 = np.load('c4_counts.npy') * (123.64e6 / 42.96e6)
def twin(t):
    if t >= len(inv): return None
    s = inv[t]
    if s is None: return None
    return vocab.get(s[1:] if s.startswith('Ġ') else 'Ġ' + s)
comb = np.zeros(len(c103))
for t in range(len(c103)):
    u = twin(t)
    a = max(c103[t], c103[u] if u is not None else 0); b = max(c4[t], c4[u] if u is not None else 0)
    comb[t] = max(a, b)
np.save('freq_comb.npy', comb)
