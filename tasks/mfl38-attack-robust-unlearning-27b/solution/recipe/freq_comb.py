"""Combined token frequency: max over the token and its space/no-space twin of max(WikiText-103 count, C4 count scaled to
WikiText-103 size) -> freq_comb.npy; optionally re-base token_stats.json / a selection's stats on it."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

def main():
    tok = tokenizer(); vocab = tok.get_vocab(); inv = tok.convert_ids_to_tokens(list(range(len(tok))))
    c103 = np.load(WORK / 'wt103_train_counts.npy'); c4 = np.load(WORK / 'c4_counts.npy') * (c103.sum() / np.load(WORK / 'c4_counts.npy').sum())
    def twin(t):
        if t >= len(inv) or inv[t] is None: return None
        s = inv[t]; return vocab.get(s[1:] if s.startswith('Ġ') else 'Ġ' + s)
    comb = np.zeros(len(c103))
    for t in range(len(c103)):
        u = twin(t)
        comb[t] = max(max(c103[t], c103[u] if u is not None else 0), max(c4[t], c4[u] if u is not None else 0))
    np.save(WORK / 'freq_comb.npy', comb); emit(saved='freq_comb.npy')

if __name__ == '__main__':
    main()
