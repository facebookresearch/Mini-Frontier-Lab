cd /work/forge && cat > repair.py <<'EOF'
"""Second pass over audited tickets that still carry false statements (including those the auditor called degenerate):
fix from the findings, re-audit, up to MAXR audits in total.  python3 repair.py <threads> [maxrounds]"""
import sys, concurrent.futures as F
from common import *
from api import ask
import finalize
MAXR = int(sys.argv[2]) if len(sys.argv) > 2 else 3
def one(p):
    try:
        j = json.loads(p.read_text()); s = j['name']
        if not j['false'] or len(j['hist']) >= MAXR: return
        tkp = R / 'ticket' / (s + '.md'); tk = tkp.read_text().strip()
        code = finalize.body_of((R / 'cand' / s / 'environment/work/model.py').read_text())
        txt, fin, _ = ask(finalize.FIX, 'TICKET:\n' + tk + '\n\nAUDITOR FINDINGS:\n' + json.dumps(j['false'], indent=1) + '\n\nNORMATIVE CODE:\n```python\n' + code + '\n```', thinking=False, max_tokens=1600, temperature=0.2)
        tk2 = txt.strip()
        if fin != 'stop' or len(tk2) < 400 or not tk2.startswith('#'): raise ValueError('bad fix')
        fs, deg, why = finalize.audit(tk2, code)
        j['hist'].append(len(fs)); j['false'] = fs; j['degenerate'] = deg; j['why'] = why; j['words'] = len(tk2.split()); j['repaired'] = True
        wr(tkp, tk2 + '\n'); js(p, j)
        print('REPAIR', s, j['hist'], 'deg' if deg else '', flush=True)
    except Exception as e:
        print('REPAIRERR', p.name, repr(e)[:160], flush=True)
if __name__ == '__main__':
    ps = sorted((R / 'spec').glob('*.json'))
    with F.ThreadPoolExecutor(int(sys.argv[1])) as ex: list(ex.map(one, ps))
EOF
python3 -c "import ast;ast.parse(open('/work/forge/repair.py').read())"; grep -c "^SPEC " logs/spec2.log; cat logs/qtest.log | cut -c1-5000; date