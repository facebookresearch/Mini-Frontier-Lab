cd /work/forge && cat > finalize.py <<'EOF'
"""Final text for each candidate: (1) ticket rewritten from the normative code, (2) independent false-statement check,
(3) one repair round, (4) final folder with the neutral model docstring; records verdicts in spec/<name>.json."""
import sys, ast, concurrent.futures as F
from common import *
from api import ask
import sedlane, ticket as T
WRITE = T.SYS
PSWRITE = WRITE.replace("Do not mention sed, Python variable names", "Do not mention PostScript, Python variable names").replace("each recognised line form and its effect on the state; what is emitted and when; what happens at end of input; notable edge behaviour visible in the code (missing delimiters, unknown keys, repeated definitions, empty fields, case handling, trimming)", "the job fields the policy reads (names, types, meaning); how marks are computed and in which order they are emitted; notable edge behaviour visible in the code (empty lists, clipping, overflow to a new row or page, skipped items)")
CHECK = """You audit an engineering ticket against the code that defines the required behaviour. The code is normative and public; the ticket is a summary of it. Find statements in the ticket that are FALSE for the code (for some input the code behaves differently from what the ticket says), and say whether the policy is degenerate.
Work through the ticket sentence by sentence; for each behavioural claim, trace the code. Ignore omissions (the ticket may be less detailed than the code). Ignore style.
A policy is degenerate if it obviously fails to do anything coherent: state that is written but never read or read but never written so that a whole described mechanism is dead, output that never depends on the input, or all lines handled identically.
Answer with only a JSON object: {"false_statements": [{"quote": "<exact sentence from the ticket>", "why": "<what the code does instead, with a concrete input>"}], "degenerate": true|false, "degenerate_why": "<short>"}"""
FIX = """You correct an engineering ticket. The code is normative. An auditor listed statements that it believes are false. For each one, check the code yourself: if the statement is false or doubtful, rewrite it to match the code exactly or delete it; keep everything else. Never add promises about the inputs. Output only the corrected ticket (Markdown, starting with '# ')."""
def body_of(pub):
    tree = ast.parse(pub); first = tree.body[0]
    if isinstance(first, ast.Expr) and isinstance(getattr(first, 'value', None), ast.Constant) and isinstance(first.value.value, str):
        return '\n'.join(pub.split('\n')[first.end_lineno:]).lstrip('\n')
    return pub
def parse_json(txt):
    m = re.search(r'\{.*\}', txt, re.S)
    return json.loads(m.group(0))
def audit(tk, code):
    txt, fin, _ = ask(CHECK, 'TICKET:\n' + tk + '\n\nNORMATIVE CODE:\n```python\n' + code + '\n```', thinking=True, budget=7000, max_tokens=10000, temperature=0.2)
    j = parse_json(txt); return [f for f in j.get('false_statements', []) if isinstance(f, dict) and f.get('quote')], bool(j.get('degenerate')), str(j.get('degenerate_why', ''))[:200]
def one(s):
    out = R / 'spec' / (s + '.json')
    if out.exists(): return
    try:
        t = R / 'cand' / s; kind = 'ps' if s.startswith('ps-') else 'sed'
        pub = (t / 'environment/work/model.py').read_text(); code = body_of(pub)
        old = ast.get_docstring(ast.parse(pub)) or ''
        txt, fin, _ = ask(PSWRITE if kind == 'ps' else WRITE, 'OLD DRAFT DESCRIPTION (may be inaccurate):\n' + old + '\n\nNORMATIVE CODE:\n```python\n' + code + '\n```\n\nWrite the new description now.', thinking=True, budget=6000, max_tokens=9000, temperature=0.3)
        tk = txt.strip()
        if fin != 'stop' or len(tk) < 400 or not tk.startswith('#'): raise ValueError('bad ticket')
        hist = []
        fs, deg, why = audit(tk, code); hist.append(len(fs))
        if fs and not deg:
            txt, fin, _ = ask(FIX, 'TICKET:\n' + tk + '\n\nAUDITOR FINDINGS:\n' + json.dumps(fs, indent=1) + '\n\nNORMATIVE CODE:\n```python\n' + code + '\n```', thinking=True, budget=6000, max_tokens=9000, temperature=0.2)
            tk2 = txt.strip()
            if fin == 'stop' and len(tk2) > 400 and tk2.startswith('#'):
                tk = tk2; fs, deg, why = audit(tk, code); hist.append(len(fs))
        wr(R / 'ticket' / (s + '.md'), tk + '\n')
        js(out, {'name': s, 'kind': kind, 'false': fs, 'hist': hist, 'degenerate': deg, 'why': why, 'words': len(tk.split())})
        print('SPEC', s, hist, 'deg' if deg else '', flush=True)
    except Exception as e:
        print('SPECERR', s, repr(e)[:160], flush=True)
NEUTRAL = {'sed': '"""Normative text policy: rewrite(text) maps one input document to the required output document."""\n',
           'ps': '"""Normative layout policy: evaluate(job) maps one job to the required display list."""\n'}
def final_folder(s):
    """Build final/<s> from cand/<s> with the verified ticket; returns True when built."""
    sp = R / 'spec' / (s + '.json'); tkp = R / 'ticket' / (s + '.md')
    if not sp.exists() or not tkp.exists(): return False
    j = json.loads(sp.read_text())
    if j['degenerate'] or j['false']: return False
    src = R / 'cand' / s; dst = R / 'final' / s; shutil.rmtree(dst, ignore_errors=True); shutil.copytree(src, dst)
    kind = j['kind']; pub = (src / 'environment/work/model.py').read_text(); newpub = NEUTRAL[kind] + body_of(pub)
    compile(newpub, 'model.py', 'exec')
    wr(dst / 'environment/work/model.py', newpub); wr(dst / 'tests/model.py', newpub)
    io = sedlane.SEDIO if kind == 'sed' else __import__('pslane').PSIO
    wr(dst / 'instruction.md', tkp.read_text().strip() + '\n\n' + io + '\n'); return True
if __name__ == '__main__':
    (R / 'spec').mkdir(exist_ok=True); (R / 'ticket').mkdir(exist_ok=True); (R / 'final').mkdir(exist_ok=True)
    names = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    with F.ThreadPoolExecutor(int(sys.argv[2])) as ex: list(ex.map(one, names))
EOF
rm -rf ticket; ls cand | grep -v '^ps-' > /tmp/spec1.txt; wc -l < /tmp/spec1.txt; nohup python3 finalize.py /tmp/spec1.txt 90 > logs/spec1.log 2>&1 &
sleep 1; echo started