cd /work/forge && cat > audit2.py <<'EOF'
"""Second, independent audit of each verified ticket by the other served model (Qwen3.8-27B, thinking on).
python3 audit2.py <list> <threads>   -> spec2/<name>.json  {name, false:[{quote,why}], verdict: clean|flagged|none}"""
import sys, concurrent.futures as F
from common import *
from api import ask
import finalize
def one(s):
    out = R / 'spec2' / (s + '.json')
    if out.exists(): return json.loads(out.read_text())
    try:
        tk = (R / 'ticket' / (s + '.md')).read_text(); code = finalize.body_of((R / 'cand' / s / 'environment/work/model.py').read_text())
        txt, fin, _ = ask(finalize.CHECK, 'TICKET:\n' + tk + '\n\nNORMATIVE CODE:\n```python\n' + code + '\n```', engine='q', thinking=True, max_tokens=7000, temperature=0.2)
        try:
            j = finalize.parse_json(txt); fs = [f for f in j.get('false_statements', []) if isinstance(f, dict) and f.get('quote')]
            r = {'name': s, 'false': fs, 'verdict': 'flagged' if fs else 'clean', 'deg': bool(j.get('degenerate'))}
        except Exception:
            r = {'name': s, 'false': [], 'verdict': 'none', 'fin': fin}
    except Exception as e:
        r = {'name': s, 'false': [], 'verdict': 'none', 'err': repr(e)[:120]}
    if r['verdict'] != 'none' or 'err' not in r: js(out, r)
    print('A2', s, r['verdict'], len(r['false']), flush=True); return r
if __name__ == '__main__':
    (R / 'spec2').mkdir(exist_ok=True)
    names = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    with F.ThreadPoolExecutor(int(sys.argv[2])) as ex: list(ex.map(one, names))
EOF
grep -c "^SPEC " logs/spec2.log; grep "^SPEC" logs/spec2.log | head -20; date