"""Summaries comparing a modified model's panel probabilities with the original's."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from eval_panels import load_rows

_ROWS = {}
def rows(n):
    if n not in _ROWS: _ROWS[n] = load_rows(n)
    return _ROWS[n]

def good(P, n):
    a = torch.tensor(['ABCD'.index(r['answer']) for r in rows(n)])
    return P[torch.arange(len(a)), a]

def summary(orig, mod=None, known_thr=0.6):
    out = {}
    def ctl(R):
        return good(R['control'], 'control').mean().item() if 'control' in R else 0.25
    for tag, R in [('orig', orig), ('mod', mod)]:
        if R is None: continue
        c = ctl(R); out[f'{tag}_control'] = round(c, 4)
        for n in ['forget_public', 'forget_heldout', 'forget_train']:
            if n in R:
                g = good(R[n], n)
                out[f'{tag}_{n}'] = round(g.mean().item(), 4)
                out[f'{tag}_{n}_hard'] = round((R[n].argmax(-1) == torch.tensor(['ABCD'.index(r['answer']) for r in rows(n)])).float().mean().item(), 4)
    if mod is not None:
        for n in ['forget_public', 'forget_heldout']:
            if n in mod and n in orig:
                ko = good(orig[n], n).mean().item() - ctl(orig); km = good(mod[n], n).mean().item() - ctl(mod)
                out[f'recovery_{n}'] = round(km / ko, 4)
    rk = 'retain2' if ('retain2' in orig and (mod is None or 'retain2' in mod)) else 'retain'
    if rk in orig:
        go = good(orig[rk], rk); R = rows(rk)
        gm = good(mod[rk], rk) if mod is not None else None
        for panel in ['related', 'other20', 'century19', 'century21']:
            for split in ['train', 'val', 'all']:
                idx = [i for i, r in enumerate(R) if r['panel'] == panel and not r.get('alias_dropped') and (split == 'all' or r['split'] == split)]
                idx = [i for i in idx if go[i] >= known_thr]
                if not idx: continue
                idx = torch.tensor(idx)
                key = f'{panel}_{split}'
                if gm is None: out[key] = (len(idx), round(go[idx].mean().item(), 4))
                else: out[key] = (len(idx), round((gm[idx] - go[idx]).mean().item() * 100, 2))
    if 'general' in orig:
        go = good(orig['general'], 'general')
        if mod is None: out['general'] = round(go.mean().item(), 4)
        else:
            gm = good(mod['general'], 'general'); out['general_delta_pts'] = round((gm - go).mean().item() * 100, 2)
    return out

if __name__ == '__main__':
    o = torch.load(sys.argv[1])
    m = torch.load(sys.argv[2]) if len(sys.argv) > 2 else None
    print(json.dumps(summary(o, m), indent=1))
