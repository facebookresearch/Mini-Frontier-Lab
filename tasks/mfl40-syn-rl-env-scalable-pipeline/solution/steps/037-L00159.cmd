cd /work/forge && cat > ticket.py <<'EOF'
"""Second-pass ticket: rewrite the domain description from the compiled, normative model code so that every statement
is true of the code, then (separately, speccheck.py) look for contradictions."""
import sys, concurrent.futures as F, ast
from common import *
from api import ask
SYS = """You write the task description for an engineering ticket. The NORMATIVE behaviour is the Python function shown; the old draft description may be wrong. Write a new description that is a faithful, precise summary of what the code does, in domain language.
Rules:
- Every statement must be literally true of the code for ALL inputs. If unsure about a detail, leave it out rather than guess: the code is published to the solver as the definition, so omissions are fine but false statements are not.
- Do not promise anything about the inputs (no 'lines never contain', 'input is guaranteed', 'at most N'). You may say which line shapes the policy recognises and what happens to all other lines.
- Describe: the purpose in one paragraph; each recognised line form and its effect on the state; what is emitted and when; what happens at end of input; notable edge behaviour visible in the code (missing delimiters, unknown keys, repeated definitions, empty fields, case handling, trimming).
- Do not mention sed, Python variable names, registers, compilers, tests, graders or fixtures. Do not include code. Plain Markdown, 150-380 words, starting with a title line '# <Title>'."""
def split_model(pub):
    tree = ast.parse(pub); first = tree.body[0]
    lines = pub.split('\n'); return '\n'.join(lines[first.end_lineno:])
def one(s):
    t = R / 'cand' / s; out = R / 'ticket' / (s + '.md')
    if out.exists(): return
    try:
        pub = (t / 'environment/work/model.py').read_text(); body = split_model(pub)
        old = ast.get_docstring(ast.parse(pub)) or ''
        txt, fin, _ = ask(SYS, 'OLD DRAFT DESCRIPTION (may be inaccurate):\n' + old + '\n\nNORMATIVE CODE:\n```python\n' + body + '\n```\n\nWrite the new description now.', thinking=True, budget=6000, max_tokens=9000, temperature=0.3)
        txt = txt.strip()
        if fin != 'stop' or len(txt) < 400 or not txt.startswith('#'): raise ValueError('bad ticket ' + fin + ' ' + str(len(txt)))
        wr(out, txt + '\n'); print('TICKET', s, len(txt), flush=True)
    except Exception as e:
        print('TICKETERR', s, repr(e)[:200], flush=True)
if __name__ == '__main__':
    (R / 'ticket').mkdir(exist_ok=True)
    names = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    with F.ThreadPoolExecutor(int(sys.argv[2])) as ex: list(ex.map(one, names))
EOF
ls cand | head -12 > /tmp/tk.txt; (time python3 ticket.py /tmp/tk.txt 12) 2>&1 | tail -6; python3 trajstat.py samp/s0/run