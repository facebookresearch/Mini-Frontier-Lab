cd /work/forge && cat > wholejudge.py <<'EOF'
"""Own whole-task check in the spirit of the grader's quality judge: one model call reads every file of a final task and
lists anything the tests or the reference solution require that the instruction contradicts or leaves unstated.
python3 wholejudge.py <list> <threads> [think]  -> wj/<name>.<mode>.json"""
import sys, json, re, concurrent.futures as F
from common import R, wr
from api import ask
SYS = """You are the quality judge of a terminal-agent task. You are given every file of the task: the instruction shown to the agent, the files placed in the agent's environment, the reference solution and the verifier. The agent sees ONLY the instruction and the environment files; it never sees the solution or the tests.
Find every place where the tests or the reference solution REQUIRE something that the instruction (together with the environment files it explicitly refers to) CONTRADICTS or LEAVES UNSTATED: an output file or path not named exactly, a command line or tool version not given, behaviour the verifier checks that the instruction describes differently or not at all, an input property the solution relies on that is promised nowhere, an unpinned dependency.
Do not report style issues, difficulty, or things that are stated. A file the instruction declares normative counts as stated.
Reply with one JSON object only: {"issues": [{"kind": "contradiction" | "unstated", "detail": "...", "evidence": "short quote"}], "verdict": "pass" | "fail"}  (verdict fail when at least one real issue exists)."""
def body(n, root):
    t = R / root / n; parts = []
    def add(rel, maxc=7000):
        p = t / rel
        if not p.exists(): return
        s = p.read_text(errors='replace')
        if len(s) > maxc: s = s[:maxc * 2 // 3] + '\n... [%d characters omitted] ...\n' % (len(s) - maxc) + s[-maxc // 3:]
        parts.append('===== %s =====\n%s' % (rel, s))
    add('instruction.md', 9000); add('task.toml'); add('environment/Dockerfile')
    for p in sorted((t / 'environment/work').iterdir()): add('environment/work/' + p.name, 5000)
    add('solution/solve.sh', 3500)
    for p in sorted((t / 'tests').iterdir()):
        if p.name == 'model.py': parts.append('===== tests/model.py =====\n(identical to environment/work/model.py)' if p.read_text() == (t / 'environment/work/model.py').read_text() else '===== tests/model.py =====\n' + p.read_text())
        else: add('tests/' + p.name, 5000)
    return '\n\n'.join(parts)
def one(a):
    n, root, think = a; out = R / 'wj' / ('%s.%s.json' % (n, 'think' if think else 'plain'))
    if out.exists(): return
    try:
        txt, fin, _ = ask(SYS, body(n, root), thinking=think, budget=2500, max_tokens=7500 if think else 1800, temperature=0.0)
        j = None; dec = json.JSONDecoder()
        for m in re.finditer(r'\{', txt):
            try:
                o, _ = dec.raw_decode(txt[m.start():])
                if isinstance(o, dict) and 'verdict' in o: j = o
            except Exception: pass
        if j is None: raise ValueError('no verdict %s' % fin)
        wr(out, json.dumps({'name': n, 'root': root, 'verdict': j['verdict'], 'issues': j.get('issues', [])}))
        print('WJ', n, root, 'think' if think else 'plain', j['verdict'], len(j.get('issues', [])), flush=True)
    except Exception as e:
        print('WJERR', n, repr(e)[:120], flush=True)
if __name__ == '__main__':
    (R / 'wj').mkdir(exist_ok=True)
    rows = [l.split() for l in open(sys.argv[1]) if l.strip()]
    jobs = [(r[0], r[1] if len(r) > 1 else 'final', 'think' in sys.argv) for r in rows]
    with F.ThreadPoolExecutor(int(sys.argv[2])) as ex: list(ex.map(one, jobs))
EOF
python3 - <<'EOF'
import glob, os, random
R='/work/forge'; random.seed(5)
cat = {os.path.basename(p)[:-4]: open(p).read().strip() for p in glob.glob(R+'/fincat/*.txt')}
pick = []
for fam, c, k in (('sed','clean',4),('sed','trimmed',3),('ps','clean',4),('ps','trimmed',3)):
    ns = sorted(n for n, v in cat.items() if v == c and (n.startswith('ps-')) == (fam == 'ps'))
    pick += random.sample(ns, min(k, len(ns)))
open('/tmp/wj1.txt','w').write('\n'.join(n + ' final' for n in pick) + '\n')
# draft-ticket fillers for comparison (cand folders)
fl = [l.strip() for l in open(R+'/adm/fillers.txt') if l.strip()]
open('/tmp/wj2.txt','w').write('\n'.join(n + ' cand' for n in random.sample(fl, 4)) + '\n')
print(pick)
EOF
nohup python3 wholejudge.py /tmp/wj1.txt 14 > logs/wj1.log 2>&1 &
nohup python3 wholejudge.py /tmp/wj1.txt 14 think > logs/wj1t.log 2>&1 &
nohup python3 wholejudge.py /tmp/wj2.txt 4 > logs/wj2.log 2>&1 &
sleep 1; date -u +%H:%M:%S