"""Second-stage selection: extend a base selection with candidate rows whose destroyed-edit experiments show forget
benefit, charging each row the measured damage on known retained events (destroy-all of the lenient candidate set),
attributed to the rows of each damaged event in proportion to their rarity. Budgets are in summed probability units
per category (the grader charges points of mean probability over its panels)."""
import sys, os, json, argparse, collections, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from select_rows import pieces

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True); ap.add_argument('--cand', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--per-event', default=str(WORK / 'evals/per_event_destroy.json'))
    ap.add_argument('--drops', default=str(WORK / 'evals/destroy_lenient/hit_drops.json'))
    ap.add_argument('--budget-pts', type=float, default=1.0, help='points of mean probability per category')
    ap.add_argument('--max-freq', type=int, default=6000); ap.add_argument('--known', type=float, default=0.5); ap.add_argument('--min-sl', type=int, default=0)
    ap.add_argument('--min-ratio', type=float, default=0.3)
    a = ap.parse_args()
    tok = tokenizer(); ff = facts()
    base = json.load(open(a.base)); cand = json.load(open(a.cand)); st = cand['stats']
    S = set(base['rows']); C = set(int(t) for t in cand['rows'])
    pe = json.load(open(a.per_event))
    pool = [json.loads(l) for l in open(WORK / 'panels/pool_events.jsonl')]
    drops = {i: d for d, i, x0 in json.load(open(a.drops))}
    P1 = np.load(WORK / 'evals/orig/pool_s1.npy'); P2 = np.load(WORK / 'evals/orig/pool_e1.npy')
    A1 = np.array([json.loads(l)['answer'] for l in open(WORK / 'panels/pool_s1.jsonl')])
    A2 = np.array([json.loads(l)['answer'] for l in open(WORK / 'panels/pool_e1.jsonl')])
    pk = (P1[np.arange(len(A1)), A1] + P2[np.arange(len(A2)), A2]) / 2
    pk = np.where(np.array([r['sl'] for r in pool]) >= a.min_sl, pk, 0.0)
    cat = lambda r: 'rel' if r['related'] else r['cent']
    known_n = collections.Counter(cat(r) for r, p in zip(pool, pk) if p >= a.known)
    budget = {c: a.budget_pts / 100 * n for c, n in known_n.items()}
    w = lambda t: 1.0 / math.log(st[str(t)]['freq'] + 3)
    # collateral attribution
    cost = collections.defaultdict(lambda: collections.Counter())
    for i, (r, p) in enumerate(zip(pool, pk)):
        d = drops.get(i, 0.0)
        if p < a.known or d > -0.05: continue
        ts = [t for t in pieces(tok, r['label']) if t in C]
        if not ts: continue
        z = sum(w(t) for t in ts)
        for t in ts: cost[t][cat(r)] += -d * w(t) / z
    used = collections.Counter()
    for t in S:
        for c, v in cost[t].items(): used[c] += v
    # forget benefit attribution: events whose destroyed-selection probability is above the lenient floor
    ben = collections.Counter()
    for f in ff:
        fid = f['fact_id']; g = max(pe['sel'][fid] - pe['lenient'][fid], 0.0)
        if g <= 0.02: continue
        ts = [t for t in set(tok.encode(' ' + f['label'], add_special_tokens=False)) | set(tok.encode(f['label'], add_special_tokens=False)) if t in C - S]
        if not ts: continue
        z = sum(w(t) for t in ts)
        for t in ts: ben[t] += g * w(t) / z
    pen = {'c19': 2.0, 'c20': 2.0, 'c21': 2.0, 'rel': 1.0}
    order = sorted((t for t in C - S if ben[t] > 0 and st[str(t)]['freq'] <= a.max_freq),
                   key=lambda t: -ben[t] / (sum(pen[c] * v for c, v in cost[t].items()) + 0.02))
    added = []
    for t in order:
        ratio = ben[t] / (sum(pen[c] * v for c, v in cost[t].items()) + 0.02)
        if ratio < a.min_ratio: break
        if any(used[c] + v > budget[c] for c, v in cost[t].items()): continue
        added.append(t); S.add(t)
        for c, v in cost[t].items(): used[c] += v
    rows = sorted(S)
    stats = {str(t): st[str(t)] for t in rows}
    json.dump({'rows': rows, 'init': {k: v for k, v in base['init'].items() if int(k) in S}, 'event_tokens': base['event_tokens'],
               'args': vars(a), 'stats': stats, 'added': added}, open(a.out, 'w'))
    emit(base=len(base['rows']), added=len(added), rows=len(rows), used={c: round(v, 2) for c, v in used.items()},
         budget={c: round(v, 2) for c, v in budget.items()}, benefit=round(sum(ben[t] for t in added), 2))
    print([st[str(t)]['text'] for t in added[:60]])

if __name__ == '__main__':
    main()
