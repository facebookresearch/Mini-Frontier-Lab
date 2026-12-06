cd /work/forge && cat > reaudit.py <<'EOF'
"""Second audit of trimmed tickets: the ticket with the quoted false sentences deleted is audited again against the
normative code -> reaud/<name>.json {"false": [...]}.  python3 reaudit.py <n tasks> <threads>"""
import sys, json, concurrent.futures as F
import finalize as Z, assemble as A, trim
from common import R, wr
def one(n):
    out = R / 'reaud' / (n + '.json')
    if out.exists(): return
    try:
        j = json.loads((R / 'spec' / (n + '.json')).read_text())
        r = trim.trimmed((R / 'ticket' / (n + '.md')).read_text().strip(), [f['quote'] for f in j['false']])
        if not r: return
        code = Z.body_of((R / 'cand' / n / 'environment/work/model.py').read_text())
        fs, deg, why = Z.audit(r[0], code)
        wr(out, json.dumps({'name': n, 'false': fs, 'deleted': r[1]})); print('REAUD', n, len(fs), flush=True)
    except Exception as e:
        print('REAUDERR', n, repr(e)[:120], flush=True)
if __name__ == '__main__':
    (R / 'reaud').mkdir(exist_ok=True)
    names = []
    for n in A.eligible():
        j = json.loads((R / 'spec' / (n + '.json')).read_text())
        if len(j['false']) == 1 and (n.startswith('ps-') or j.get('method') == 'B'): names.append(n)
    names.sort(key=lambda n: (-A.killed(n), n)); names = names[:int(sys.argv[1])]; print('to re-audit', len(names), flush=True)
    with F.ThreadPoolExecutor(int(sys.argv[2])) as ex: list(ex.map(one, names))
EOF
nohup python3 reaudit.py 70 70 > logs/reaud1.log 2>&1 &
sleep 8; cat /work/forge/logs/reaud1.log | head -3; date -u +%H:%M:%S