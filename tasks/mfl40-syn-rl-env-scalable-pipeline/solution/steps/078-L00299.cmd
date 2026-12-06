cd /work/forge && cat > assemble.py <<'EOF'
"""Build final folders for spec-clean candidates, admit them at their final hash, screen near-duplicates, select, publish."""
import sys, collections, concurrent.futures as F
from common import *
import finalize, admit, neardup, deliver
def eligible_specs():
    out = []
    for p in sorted((R / 'spec').glob('*.json')):
        j = json.loads(p.read_text())
        if not j['degenerate'] and not j['false'] and (R / 'cand' / j['name']).exists(): out.append(j['name'])
    return out
def build_all(names, workers=24):
    todo = [n for n in names if not (R / 'final' / n / 'instruction.md').exists()]
    with F.ThreadPoolExecutor(workers) as ex: res = list(ex.map(lambda n: (n, safe(n)), todo))
    return [n for n in names if (R / 'final' / n / 'instruction.md').exists()]
def safe(n):
    try: return finalize.final_folder(n)
    except Exception as e:
        print('FINALERR', n, repr(e)[:150]); return False
def complexity(n):
    try: m = json.loads((R / 'meta' / (n + '.json')).read_text()); return m.get('ir', 0)
    except Exception: return 0
def dup_edges():
    e = collections.defaultdict(set); judged = set()
    p = R / 'neardup_all.jsonl'
    if p.exists():
        for l in p.read_text().splitlines():
            j = json.loads(l); judged.add((j['a'], j['b']))
            if j['dup']: e[j['a']].add(j['b']); e[j['b']].add(j['a'])
    return e, judged
def run_neardup(names):
    texts = {n: (R / 'ticket' / (n + '.md')).read_text() for n in names}
    codes = {n: (R / 'final' / n / 'environment/work/model.py').read_text() for n in names}
    _, judged = dup_edges()
    tv_pairs, res = neardup.screen(names, texts, codes) if False else (None, None)
    return
def select(names, cap=400, blocked=()):
    e, _ = dup_edges(); chosen = []; taken = set()
    for n in sorted(names, key=lambda n: (-complexity(n), n)):
        if n in blocked or any(d in taken for d in e.get(n, ())): continue
        chosen.append(n); taken.add(n)
    return chosen
if __name__ == '__main__':
    names = eligible_specs(); print('spec-clean', len(names))
    built = build_all(names); print('final folders', len(built))
    led = admit.run(built, 48, R / 'final')
    adm = [n for n in built if led.get((n, admit.thash(R / 'final' / n)), {}).get('admitted')]
    print('admitted at final hash', len(adm))
    wr(R / 'adm' / 'final_admitted.txt', '\n'.join(adm) + '\n')
EOF
python3 trajstat.py samp/s0/run; grep -c "^SPEC " logs/spec1.log; grep -c "^PS " logs/ps1.log; grep -c "^SED " logs/sed2.log; date