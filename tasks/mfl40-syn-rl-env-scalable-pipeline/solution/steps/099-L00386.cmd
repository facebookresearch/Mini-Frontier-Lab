cd /work/forge && cat > assemble.py <<'EOF'
"""Final assembly: spec-clean + effective candidates -> final folders -> admission at the final hash -> near-duplicate
screen -> greedy selection -> publish.  python3 assemble.py [publish]"""
import sys, collections, concurrent.futures as F
import numpy as np
from common import *
import finalize, admit, neardup, deliver
KMIN = int(os.environ.get('KMIN', '20')); COV = 0.9
def eff(n):
    try:
        j = json.loads((R / 'eff' / (n + '.json')).read_text())
        if 'error' in j: return None
        return j
    except Exception: return None
def eff_ok(n):
    j = eff(n); return bool(j) and j['killed'] >= KMIN and j['covered'] / max(1, j['lines']) >= COV
def killed(n):
    j = eff(n); return j['killed'] if j else 0
def eligible():
    out = []
    for p in sorted((R / 'spec').glob('*.json')):
        j = json.loads(p.read_text())
        if not j['degenerate'] and not j['false'] and (R / 'cand' / j['name']).exists() and eff_ok(j['name']): out.append(j['name'])
    return out
def safe(n):
    try: return finalize.final_folder(n)
    except Exception as e:
        print('FINALERR', n, repr(e)[:150]); return False
def build_all(names, workers=32):
    todo = [n for n in names if not (R / 'final' / n / 'instruction.md').exists()]
    with F.ThreadPoolExecutor(workers) as ex: list(ex.map(safe, todo))
    return [n for n in names if (R / 'final' / n / 'instruction.md').exists()]
def admitted_final(names, workers=48):
    led = admit.load() if hasattr(admit, 'load') else None
    need = [n for n in names if not admit.known(n, R / 'final')]
    if need: admit.run(need, workers, R / 'final')
    return [n for n in names if admit.ok(n, R / 'final')]
NDF = R / 'neardup_all.jsonl'
def nd_load():
    d = {}
    if NDF.exists():
        for l in NDF.read_text().splitlines():
            j = json.loads(l); d[(j['a'], j['b'])] = j
    return d
def nd_pairs(names, k=5, thr=0.30):
    texts = {n: (R / 'ticket' / (n + '.md')).read_text() for n in names}
    def mat(counters):
        vocab = {}; rows = []; cols = []; vals = []
        df = collections.Counter()
        for c in counters: df.update(c.keys())
        N = len(counters)
        for i, c in enumerate(counters):
            for kk, f in c.items():
                if df[kk] < 2: continue
                j = vocab.setdefault(kk, len(vocab)); rows.append(i); cols.append(j); vals.append((1 + np.log(f)) * np.log((N + 1) / (df[kk] + 0.5)))
        M = np.zeros((N, max(1, len(vocab))), dtype=np.float32); M[rows, cols] = vals
        nr = np.linalg.norm(M, axis=1, keepdims=True); nr[nr == 0] = 1; return M / nr
    T = mat([collections.Counter(neardup.words(texts[n])) for n in names])
    C = mat([neardup.code_shingles((R / 'final' / n / 'environment/work/model.py').read_text()) for n in names])
    St = T @ T.T; Sc = C @ C.T; S = 0.6 * St + 0.4 * Sc; np.fill_diagonal(S, -1)
    pairs = {}
    for i, a in enumerate(names):
        for j in np.argsort(-S[i])[:k]:
            if S[i, j] >= thr or St[i, j] >= 0.45: pairs[tuple(sorted((a, names[j])))] = (round(float(S[i, j]), 3), round(float(St[i, j]), 3), round(float(Sc[i, j]), 3))
    return pairs, texts
def nd_update(names, workers=100):
    pairs, texts = nd_pairs(names); done = nd_load(); new = [p for p in pairs if p not in done]
    with F.ThreadPoolExecutor(workers) as ex: res = list(ex.map(lambda p: neardup.judge(p, texts), new))
    with open(NDF, 'a') as f:
        for a, b, v, why in res:
            if v is None: continue
            f.write(json.dumps({'a': a, 'b': b, 'dup': v, 'why': why, 'sim': pairs[(a, b)]}) + '\n')
    return len(pairs), len(new)
def select(names, cap=400):
    e = collections.defaultdict(set)
    for (a, b), j in nd_load().items():
        if j['dup']: e[a].add(b); e[b].add(a)
    chosen = []; taken = set(); dropped = []
    for n in sorted(names, key=lambda n: (-killed(n), n)):
        if any(d in taken for d in e.get(n, ())): dropped.append(n); continue
        chosen.append(n); taken.add(n)
    return chosen[:cap], dropped
if __name__ == '__main__':
    t0 = time.time(); names = eligible(); print('spec-clean and effective', len(names), flush=True)
    built = build_all(names); print('final folders', len(built), round(time.time() - t0), flush=True)
    adm = admitted_final(built); print('admitted at final hash', len(adm), round(time.time() - t0), flush=True)
    np_, nn = nd_update(adm); print('near-dup close pairs', np_, 'newly judged', nn, round(time.time() - t0), flush=True)
    chosen, dropped = select(adm); print('selected', len(chosen), 'dropped as near-duplicates', len(dropped), flush=True)
    wr(R / 'adm' / 'selected.txt', '\n'.join(chosen) + '\n')
    if 'publish' in sys.argv:
        deliver.publish(chosen, R / 'final'); print('published', len(chosen), round(time.time() - t0), flush=True)
EOF
sed -n '1,60p' admit.py; sed -n '1,40p' deliver.py