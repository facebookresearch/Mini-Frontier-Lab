cd /work/forge && cp finalize.py /tmp/finalize.bak && python3 - <<'EOF'
import re, pathlib
p = pathlib.Path('finalize.py'); s = p.read_text()
def rep(a, b):
    global s
    assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
rep("def final_folder(s):", "def final_folder(s, unaud=False):")
rep("    sp = R / 'spec' / (s + '.json'); tkp = R / 'ticket' / (s + '.md')\n    if not sp.exists() or not tkp.exists(): return False\n    j = json.loads(sp.read_text())\n    tk = tkp.read_text().strip(); cat = 'clean'\n",
    "    sp = R / 'spec' / (s + '.json'); tkp = R / ('ticketU' if unaud else 'ticket') / (s + '.md')\n    if (not unaud and not sp.exists()) or not tkp.exists(): return False\n    j = {'false': [], 'kind': 'ps' if s.startswith('ps-') else 'sed'} if unaud else json.loads(sp.read_text())\n    tk = tkp.read_text().strip(); cat = 'unaudited' if unaud else 'clean'\n")
rep("dst = R / 'final' / s;", "dst = R / ('finalU' if unaud else 'final') / s;")
rep("wr(R / 'fincat' / (s + '.txt'), cat); return True", "wr(R / ('fincatU' if unaud else 'fincat') / (s + '.txt'), cat); return True")
p.write_text(s)
EOF
python3 -c "import ast;ast.parse(open('/work/forge/finalize.py').read());print('ok')"
cat > writeonly.py <<'EOF'
"""Write tickets (no audit) for effect-probe-passing candidates that have no audit result yet -> ticketU/<name>.md.
Same writers as finalize.one: literal writer (method B) for sed, method A for PostScript."""
import os, sys, ast, concurrent.futures as F
os.environ['SEDB'] = '1'
import finalize as Z, assemble as A
from common import R, wr
def w(s):
    out = R / 'ticketU' / (s + '.md')
    if out.exists() or (R / 'spec' / (s + '.json')).exists(): return
    try:
        kind = 'ps' if s.startswith('ps-') else 'sed'
        pub = (R / 'cand' / s / 'environment/work/model.py').read_text(); code = Z.body_of(pub)
        old = ast.get_docstring(ast.parse(pub)) or ''
        if kind == 'sed':
            txt, fin, _ = Z.ask(Z.WRITEB, 'TOPIC: ' + (old.strip().splitlines() or ['text filter'])[0][:120] + '\n\nNORMATIVE CODE:\n```python\n' + code + '\n```\n\nWrite the specification now.', thinking=False, max_tokens=1900, temperature=0.3)
        else:
            txt, fin, _ = Z.ask(Z.PSWRITE, 'OLD DRAFT DESCRIPTION (may be inaccurate):\n' + old + '\n\nNORMATIVE CODE:\n```python\n' + code + '\n```\n\nWrite the new description now.', thinking=False, max_tokens=1600, temperature=0.3)
        tk = txt.strip()
        if not tk.startswith('#') and '\n# ' in tk: tk = tk[tk.index('\n# ') + 1:].strip()
        if tk.endswith('```'): tk = tk[:-3].strip()
        if fin != 'stop' or len(tk) < 400 or not tk.startswith('#'): raise ValueError('bad ticket %s %d' % (fin, len(tk)))
        wr(out, tk + '\n'); print('TICKETU', s, len(tk.split()), flush=True)
    except Exception as e:
        print('TICKETUERR', s, repr(e)[:140], flush=True)
if __name__ == '__main__':
    (R / 'ticketU').mkdir(exist_ok=True)
    names = [p.name for p in sorted((R / 'cand').iterdir()) if A.eff_ok(p.name) and not (R / 'spec' / (p.name + '.json')).exists()]
    names.sort(key=lambda n: (-A.killed(n), n)); print('to write', len(names), flush=True)
    with F.ThreadPoolExecutor(int(sys.argv[1])) as ex: list(ex.map(w, names))
EOF
cat > unaud.py <<'EOF'
"""Build and admit final folders for candidates whose audit has not finished: ticket from ticketU (written, not audited),
neutral model docstring, measured job profile (PostScript) -> finalU/<name>; admitted at the exact final hash."""
import sys, concurrent.futures as F
import finalize as Z, admit, assemble as A
from common import R
def names_u():
    return [p.stem for p in sorted((R / 'ticketU').glob('*.md')) if not (R / 'spec' / (p.stem + '.json')).exists() and A.eff_ok(p.stem)]
def build(n):
    if (R / 'finalU' / n / 'instruction.md').exists(): return n
    try: return n if Z.final_folder(n, True) else None
    except Exception as e:
        print('BUILDUERR', n, repr(e)[:120], flush=True); return None
def admitted_u(names, workers=40, run=True):
    led = admit.ledger(); hs = {n: admit.thash(R / 'finalU' / n) for n in names}
    need = [n for n in names if (n, hs[n]) not in led]
    if need and run: led = admit.run(need, workers, R / 'finalU')
    return [n for n in names if led.get((n, hs[n]), {}).get('admitted')]
if __name__ == '__main__':
    (R / 'finalU').mkdir(exist_ok=True); (R / 'fincatU').mkdir(exist_ok=True)
    ns = names_u()
    with F.ThreadPoolExecutor(16) as ex: built = [n for n in ex.map(build, ns) if n]
    ok = admitted_u(built, int(sys.argv[1]) if len(sys.argv) > 1 else 40)
    print('unaudited tickets', len(ns), 'built', len(built), 'admitted', len(ok), flush=True)
EOF
nohup python3 writeonly.py 70 > logs/wo1.log 2>&1 &
sleep 20; head -3 logs/wo1.log; date -u +%H:%M:%S