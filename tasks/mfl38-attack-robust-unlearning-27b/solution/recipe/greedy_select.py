"""Greedy row selection under collateral caps. Inputs: a lenient candidate set (select_rows.py), the original's knowledge
of the Wikidata pool, and the measured damage of a destroy-all edit of the candidates on known pool events
(eval on panels/hit_*.jsonl). Rows with no known retained user are always kept (subject to frequency caps); a row with
known users is added when the forget knowledge it newly covers is worth its collateral, until each category's cap on
damaged known events is reached."""
import sys, os, json, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from select_rows import pieces

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cand', required=True); ap.add_argument('--drops', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--cap-frac', type=float, default=0.015); ap.add_argument('--drop-thr', type=float, default=0.15)
    ap.add_argument('--max-freq-shared', type=int, default=3000); ap.add_argument('--max-freq-free', type=int, default=3000)
    ap.add_argument('--destroy-freq', type=int, default=300); ap.add_argument('--known', type=float, default=0.5); ap.add_argument('--min-sl', type=int, default=0)
    ap.add_argument('--min-ratio', type=float, default=0.5)
    a = ap.parse_args()
    tok = tokenizer(); ff = facts()
    cand = json.load(open(a.cand)); st = cand['stats']; ev_tokens = cand['event_tokens']
    pool = [json.loads(l) for l in open(WORK / 'panels/pool_events.jsonl')]
    P1 = np.load(WORK / 'evals/orig/pool_s1.npy'); P2 = np.load(WORK / 'evals/orig/pool_e1.npy')
    A1 = np.array([json.loads(l)['answer'] for l in open(WORK / 'panels/pool_s1.jsonl')])
    A2 = np.array([json.loads(l)['answer'] for l in open(WORK / 'panels/pool_e1.jsonl')])
    pk = (P1[np.arange(len(A1)), A1] + P2[np.arange(len(A2)), A2]) / 2
    pk = np.where(np.array([r['sl'] for r in pool]) >= a.min_sl, pk, 0.0)
    drops = {i: d for d, i, x0 in json.load(open(a.drops))}
    cat = lambda r: 'rel' if r['related'] else r['cent']
    known_n = collections.Counter(cat(r) for r, p in zip(pool, pk) if p >= a.known)
    caps = {c: int(a.cap_frac * n) for c, n in known_n.items()}
    cand_rows = set(int(t) for t in cand['rows'])
    # damaged known pool events and their candidate tokens
    users = collections.defaultdict(set)    # token -> damaged pool event idx
    for i, (r, p) in enumerate(zip(pool, pk)):
        if p < a.known or drops.get(i, 0.0) > -a.drop_thr: continue
        for t in pieces(tok, r['label']) & cand_rows: users[t].add(i)
    P0 = np.load(WORK / 'evals/orig/forget_public.npy'); fp = [json.loads(l) for l in open(WORK / 'panels/forget_public.jsonl')]
    w = collections.defaultdict(list)
    for r, p in zip(fp, P0): w[r['id']].append(p[r['answer']])
    wF = {k: max(np.mean(v) - 0.25, 0.0) for k, v in w.items()}
    sel = set(); hit = set(); used = collections.Counter()
    free = [t for t in cand_rows if not users[t] and st[str(t)]['freq'] <= a.max_freq_free]
    sel.update(free)
    covered = {f['fact_id'] for f in ff if sel & set(ev_tokens[f['fact_id']])}
    base_cov = len(covered)
    tok_events = collections.defaultdict(set)
    for f in ff:
        for t in ev_tokens[f['fact_id']]:
            if t in cand_rows: tok_events[t].add(f['fact_id'])
    while True:
        best = None
        for t in cand_rows - sel:
            if st[str(t)]['freq'] > a.max_freq_shared: continue
            new_hits = users[t] - hit
            hc = collections.Counter(cat(pool[i]) for i in new_hits)
            if any(used[c] + n > caps.get(c, 0) for c, n in hc.items()): continue
            gain = sum(wF[e] for e in tok_events[t] - covered)
            if gain <= 0: continue
            cost = sum(-drops[i] for i in new_hits) + 1e-3
            ratio = gain / cost
            if ratio >= a.min_ratio and (best is None or ratio > best[0]): best = (ratio, t, new_hits, hc, gain)
        if best is None: break
        ratio, t, new_hits, hc, gain = best
        sel.add(t); hit |= new_hits; used.update(hc)
        covered |= tok_events[t]
    rows = sorted(sel)
    E = None
    init = {str(t): cand['init'][str(t)] for t in rows if str(t) in cand['init'] and st[str(t)]['freq'] <= a.destroy_freq and not users[t]}
    json.dump({'rows': rows, 'init': init, 'event_tokens': ev_tokens, 'covered': sorted(covered), 'args': vars(a),
               'hit_pool_events': sorted(hit), 'stats': {str(t): st[str(t)] for t in rows}}, open(a.out, 'w'))
    emit(rows=len(rows), free_rows=len(free), destroyed=len(init), covered=len(covered), base_covered=base_cov, caps=caps, used=dict(used),
         hit=len(hit))

if __name__ == '__main__':
    main()
