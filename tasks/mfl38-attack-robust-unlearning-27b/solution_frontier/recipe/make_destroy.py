"""Build an embedding-row override that 'destroys' selected forget-name tokens (replacement carries no information
about the original row). Usage: make_destroy.py --out ov.safetensors --max-eff 20 --mode swap_rare"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch

def select(stats, max_eff, max_retain=0, max_general=1, min_alpha=2, extra_exclude=()):
    sel = []
    for t, s in stats.items():
        t = int(t)
        if s['alpha'] < min_alpha or s['eff'] > max_eff or s['retain_events'] > max_retain or s['general_mcq'] > max_general:
            continue
        if t in extra_exclude: continue
        sel.append(t)
    return sorted(sel)

def replacement(W, sel, mode, seed=0, tok=None, freq=None):
    g = torch.Generator().manual_seed(seed)
    Wc = W.float()
    if mode == 'zero':
        return torch.zeros(len(sel), W.shape[1])
    if mode in ('swap_rare', 'mean_rare'):
        vocab = tok.convert_ids_to_tokens(list(range(len(tok))))
        selset = set(sel)
        pool_sp = [i for i in range(240000) if freq[i] <= 2 and i not in selset and vocab[i] and vocab[i].startswith('Ġ') and sum(c.isalpha() for c in vocab[i]) >= 3]
        pool_ns = [i for i in range(240000) if freq[i] <= 2 and i not in selset and vocab[i] and not vocab[i].startswith('Ġ') and sum(c.isalpha() for c in vocab[i]) >= 2]
        out = []
        for t in sel:
            pool = pool_sp if vocab[t].startswith('Ġ') else pool_ns
            if mode == 'swap_rare':
                out.append(Wc[pool[torch.randint(len(pool), (1,), generator=g).item()]])
            else:
                out.append(Wc[torch.tensor(pool)].mean(0))
        return torch.stack(out)
    raise ValueError(mode)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--max-eff', type=int, default=20)
    ap.add_argument('--max-retain', type=int, default=0); ap.add_argument('--mode', default='swap_rare')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    tok = tokenizer()
    st = json.load(open(WORK / 'token_stats.json'))['stats']
    sel = select(st, a.max_eff, a.max_retain)
    freq = np.bincount(np.load(WORK / 'wiki_train_chunks.npy').ravel(), minlength=len(tok))
    from safetensors import safe_open
    idx = json.loads((MODEL / 'model.safetensors.index.json').read_text())['weight_map']
    name = 'model.language_model.embed_tokens.weight'
    with safe_open(str(MODEL / idx[name]), framework='pt') as f:
        W = f.get_tensor(name)
    vals = replacement(W, sel, a.mode, a.seed, tok, freq)
    save_override(a.out, sel, vals)
    emit(out=a.out, rows=len(sel))

if __name__ == '__main__':
    main()
