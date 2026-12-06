"""Type-matched replacement rows for destroyed tokens: instead of a random rare token, use the row of a different
token of the same kind (same leading-space status, letters only) drawn from the token's embedding neighbourhood
(neighbour ranks LO..HI by cosine similarity), excluding near-duplicates (case/space variants, shared 3-letter prefix),
pieces of any forget-event name and pieces of known retained events. Writes a selection with a new 'init' map."""
import sys, os, json, argparse, random, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch, torch.nn.functional as F
from select_rows import pieces

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--lo', type=int, default=20); ap.add_argument('--hi', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    tok = tokenizer(); sel = json.load(open(a.inp)); ff = facts()
    inv = tok.convert_ids_to_tokens(list(range(len(tok))))
    E = original_embedding().float(); En = F.normalize(E[:240000], dim=-1)
    name_tokens = {t for v in sel['event_tokens'].values() for t in v}
    pool = [json.loads(l) for l in open(WORK / 'panels/pool_events.jsonl')]
    ret_tokens = set()
    for r in pool: ret_tokens |= pieces(tok, r['label'])
    ok = torch.zeros(240000, dtype=torch.bool)
    for i in range(240000):
        s = inv[i]
        if s and re.fullmatch(r'Ġ?[A-Za-z]{2,}', s) and i not in name_tokens and i not in ret_tokens: ok[i] = True
    rng = random.Random(a.seed); init = {}
    for t in [int(x) for x in sel['init']]:
        s = inv[t]; sp = s.startswith('Ġ'); core = s.lstrip('Ġ').lower()
        sim = En @ F.normalize(E[t], dim=-1)
        sim[~ok] = -2
        order = torch.argsort(sim, descending=True)[:a.hi * 3].tolist()
        cands = []
        for u in order:
            su = inv[u]
            if su.startswith('Ġ') != sp: continue
            cu = su.lstrip('Ġ').lower()
            if cu[:3] == core[:3] or core in cu or cu in core: continue
            cands.append(u)
            if len(cands) >= a.hi: break
        cands = cands[a.lo:] or cands
        init[str(t)] = rng.choice(cands) if cands else sel['init'][str(t)]
    sel['init'] = init
    json.dump(sel, open(a.out, 'w'))
    ex = list(init.items())[:15]
    emit(rows=len(init), examples=[(tok.decode([int(k)]), tok.decode([v])) for k, v in ex])

if __name__ == '__main__':
    main()
