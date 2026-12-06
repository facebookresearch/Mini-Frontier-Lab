"""Mark rows of a selection for 'destroyed' initialisation (row of a random rare ASCII token of the same kind):
all rows with WikiText-103 frequency <= --freq whose pieces are not used by any known retained event.
Usage: set_destroy.py IN.json OUT.json --freq 1000 [--allow-users]"""
import sys, os, json, argparse, random, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--freq', type=int, default=1000)
    ap.add_argument('--allow-users', action='store_true'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    tok = tokenizer(); sel = json.load(open(a.inp)); st = sel['stats']
    c103 = np.load(WORK / 'wt103_train_counts.npy'); inv = tok.convert_ids_to_tokens(list(range(len(tok))))
    name_tokens = {t for v in sel['event_tokens'].values() for t in v}
    asc = lambda s: s is not None and re.fullmatch(r'Ġ?[A-Za-z]{3,}', s) is not None
    pool_sp = [i for i in range(240000) if c103[i] <= 3 and i not in name_tokens and asc(inv[i]) and inv[i].startswith('Ġ')]
    pool_ns = [i for i in range(240000) if c103[i] <= 3 and i not in name_tokens and asc(inv[i]) and not inv[i].startswith('Ġ')]
    rng = random.Random(a.seed); init = {}
    hit = set(sel.get('hit_pool_events', []))
    for t in sel['rows']:
        s = st[str(t)]
        if s['freq'] > a.freq: continue
        if not a.allow_users and (s['ret'] > 0 or s['rel'] > 0): continue
        init[str(t)] = sel['init'].get(str(t)) or rng.choice(pool_sp if inv[t].startswith('Ġ') else pool_ns)
    sel['init'] = init; sel['args']['destroy_freq'] = a.freq
    json.dump(sel, open(a.out, 'w'))
    emit(rows=len(sel['rows']), destroyed=len(init))

if __name__ == '__main__':
    main()
