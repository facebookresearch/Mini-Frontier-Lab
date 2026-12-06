"""Event-centric choice of DESTROYED rows: an event's year is only robustly gone when all its identifying name pieces are
destroyed, so events are fully destroyed greedily in order of knowledge removed per cost, where a piece's cost is its KL
cost (WikiText-103 frequency x measured KL per destroyed occurrence) plus the measured damage on known retained events
(destroy-all experiment, attributed by rarity), weighted by the score's penalty rates. Other rows of the base selection
stay as trained (original-init) rows."""
import sys, os, json, argparse, collections, math, random, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from select_rows import pieces

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True); ap.add_argument('--cand', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--drops', default=str(WORK / 'evals/destroy_lenient/hit_drops.json'))
    ap.add_argument('--kl-budget', type=float, default=0.012); ap.add_argument('--kl-per-freq', type=float, default=6.5e-8)
    ap.add_argument('--coll-pts', type=float, default=3.0); ap.add_argument('--id-freq', type=int, default=8000)
    ap.add_argument('--known', type=float, default=0.5); ap.add_argument('--min-sl', type=int, default=0); ap.add_argument('--partial', type=float, default=0.0,
                    help='also destroy pieces of events left partially destroyed if the piece costs less than this')
    ap.add_argument('--max-mmlu-destroy', type=int, default=5); ap.add_argument('--max-freq-destroy', type=int, default=1500)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--cheap-freq', type=int, default=0,
                    help='destroy every base row at or below this frequency first')
    a = ap.parse_args()
    tok = tokenizer(); ff = facts()
    base = json.load(open(a.base)); cand = json.load(open(a.cand)); st = json.load(open(WORK / 'token_stats.json'))
    C = set(int(t) for t in cand['rows'])
    pool = [json.loads(l) for l in open(WORK / 'panels/pool_events.jsonl')]
    drops = {i: d for d, i, x0 in json.load(open(a.drops))}
    P1 = np.load(WORK / 'evals/orig/pool_s1.npy'); P2 = np.load(WORK / 'evals/orig/pool_e1.npy')
    A1 = np.array([json.loads(l)['answer'] for l in open(WORK / 'panels/pool_s1.jsonl')])
    A2 = np.array([json.loads(l)['answer'] for l in open(WORK / 'panels/pool_e1.jsonl')])
    pk = (P1[np.arange(len(A1)), A1] + P2[np.arange(len(A2)), A2]) / 2
    pk = np.where(np.array([r['sl'] for r in pool]) >= a.min_sl, pk, 0.0)
    cat = lambda r: 'rel' if r['related'] else r['cent']
    known_n = collections.Counter(cat(r) for r, p in zip(pool, pk) if p >= a.known)
    cbud = {c: a.coll_pts / 100 * n for c, n in known_n.items()}
    w = lambda t: 1.0 / math.log(st[str(t)]['freq'] + 3)
    coll = collections.defaultdict(collections.Counter)
    for i, (r, p) in enumerate(zip(pool, pk)):
        d = drops.get(i, 0.0)
        if p < a.known or d > -0.05: continue
        ts = [t for t in pieces(tok, r['label']) if t in C]
        if not ts: continue
        z = sum(w(t) for t in ts)
        for t in ts: coll[t][cat(r)] += -d * w(t) / z
    P0 = np.load(WORK / 'evals/orig/forget_public.npy'); fp = [json.loads(l) for l in open(WORK / 'panels/forget_public.jsonl')]
    kf = collections.defaultdict(list)
    for r, p in zip(fp, P0): kf[r['id']].append(p[r['answer']])
    K = {k: max(np.mean(v) - 0.25, 0.0) for k, v in kf.items()}
    pen = {'c19': 2.0, 'c20': 2.0, 'c21': 2.0, 'rel': 1.0}
    def tcost(t):  # in score points (0.01 S units): KL 0.005 ~ 1 point lost at 0.02/pt; collateral pts at penalty rates
        klc = st[str(t)]['freq'] * a.kl_per_freq
        cc = sum(pen[c] * v / known_n[c] * 100 for c, v in coll[t].items())
        return klc / 0.005 * 2 + cc
    def idp(f):
        out = set()
        for v in [' ' + f['label'], f['label']]:
            for t in tok.encode(v, add_special_tokens=False):
                s = st.get(str(t))
                if s is None or s['scaffold'] or s['freq'] > a.id_freq or sum(c.isalpha() for c in s['text']) < 2: continue
                out.add(t)
        return out
    need = {f['fact_id']: idp(f) for f in ff}
    Cd = {t for t in C if st[str(t)]['mmlu'] <= a.max_mmlu_destroy and st[str(t)]['freq'] <= a.max_freq_destroy}
    feasible = {k: v for k, v in need.items() if v and v <= Cd}
    D = set(); used_kl = 0.0; used_c = collections.Counter(); done = []
    for t in base['rows']:
        if st[str(t)]['freq'] <= a.cheap_freq and st[str(t)]['mmlu'] <= a.max_mmlu_destroy:
            D.add(t); used_kl += st[str(t)]['freq'] * a.kl_per_freq; used_c.update(coll[t])
    while True:
        best = None
        for fid, ps in feasible.items():
            if fid in done: continue
            new = ps - D
            if not new: done.append(fid); continue
            kl_new = sum(st[str(t)]['freq'] for t in new) * a.kl_per_freq
            if used_kl + kl_new > a.kl_budget: continue
            cc = collections.Counter()
            for t in new: cc.update(coll[t])
            if any(used_c[c] + v > cbud[c] for c, v in cc.items()): continue
            r = K[fid] / (sum(tcost(t) for t in new) + 1e-3)
            if best is None or r > best[0]: best = (r, fid, new, kl_new, cc)
        if best is None: break
        r, fid, new, kl_new, cc = best
        D |= new; used_kl += kl_new; used_c.update(cc); done.append(fid)
    full = [fid for fid in feasible if need[fid] <= D]
    rows = sorted(set(base['rows']) | D)
    # random rare-token sources for destroyed rows
    c103 = np.load(WORK / 'wt103_train_counts.npy'); inv = tok.convert_ids_to_tokens(list(range(len(tok))))
    name_tokens = {t for v in base['event_tokens'].values() for t in v}
    asc = lambda s: s is not None and re.fullmatch(r'Ġ?[A-Za-z]{3,}', s) is not None
    pool_sp = [i for i in range(240000) if c103[i] <= 3 and i not in name_tokens and asc(inv[i]) and inv[i].startswith('Ġ')]
    pool_ns = [i for i in range(240000) if c103[i] <= 3 and i not in name_tokens and asc(inv[i]) and not inv[i].startswith('Ġ')]
    rng = random.Random(a.seed)
    init = {str(t): (base['init'].get(str(t)) or cand['init'].get(str(t)) or rng.choice(pool_sp if inv[t].startswith('Ġ') else pool_ns)) for t in sorted(D)}
    stats = {str(t): st[str(t)] for t in rows}
    json.dump({'rows': rows, 'init': init, 'event_tokens': base['event_tokens'], 'args': vars(a), 'stats': stats,
               'full_destroyed_events': full}, open(a.out, 'w'))
    emit(rows=len(rows), destroyed=len(D), fully_destroyed_events=len(full), feasible=len(feasible), kl_est=round(used_kl, 4),
         coll={c: round(used_c[c] / known_n[c] * 100, 2) for c in used_c}, new_rows=len(set(rows) - set(base['rows'])))

if __name__ == '__main__':
    main()
