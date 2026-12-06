mkdir -p /work/forge/eff /work/forge/effsrc && cd /work/forge && cat > effsrc/effprobe.py <<'EOF'
"""Effective-behaviour probe. Run inside the task image with the tests dir as cwd.
Deletes each simple statement of the normative entry function (and forces each `if` both ways) and reports which
mutants change no output on any fixture document/job: statements the hidden tests cannot observe (dead or redundant code)."""
import sys, json, ast, copy, signal, time, resource
sys.path.insert(0, '.')
kind = sys.argv[1]; entry = 'rewrite' if kind == 'sed' else 'evaluate'
resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
src = open('model.py').read(); tree = ast.parse(src)
import fixtures
sets = []
for seed in (714392, 19523, 4171901):
    try: sets.append(list(fixtures.cases(seed)))
    except Exception: sets.append([])
allc = [c for cs in sets for c in cs]
class TO(BaseException): pass
def _al(*a): raise TO()
signal.signal(signal.SIGALRM, _al)
def run(t, cases, lim=0.6, base=None):
    g = {'__name__': 'model_m'}
    try: exec(compile(t, 'model_m', 'exec'), g)
    except BaseException: return None
    f = g[entry]; outs = []
    for i, c in enumerate(cases):
        try:
            signal.setitimer(signal.ITIMER_REAL, lim)
            try:
                o = f(copy.deepcopy(c))
                o = o if isinstance(o, str) else json.dumps(o, sort_keys=True, default=str)
            except TO: o = '<<timeout>>'
            except BaseException as e: o = '<<exc %s>>' % type(e).__name__
            finally: signal.setitimer(signal.ITIMER_REAL, 0)
        except TO: o = '<<timeout>>'
        outs.append(o)
        if base is not None and o != base[i]: return False
    return outs
t0 = time.time(); base = run(tree, allc, lim=5.0); bt = time.time() - t0
if base is None or any(o.startswith('<<') for o in base):
    print(json.dumps({'error': 'baseline', 'n': len(allc)})); sys.exit(0)
if bt > 4:
    allc = sets[0]; base = run(tree, allc, lim=5.0)
# line coverage of the entry function on all fixtures
fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry][0]
hit = set()
def tr(frame, ev, arg):
    if frame.f_code.co_filename != 'model_m': return None
    if ev == 'line': hit.add(frame.f_lineno)
    return tr
g = {'__name__': 'model_m'}; exec(compile(tree, 'model_m', 'exec'), g)
sys.settrace(tr)
try:
    for c in allc: g[entry](copy.deepcopy(c))
finally: sys.settrace(None)
stm = [n for n in ast.walk(fn) if isinstance(n, ast.stmt) and n is not fn and not isinstance(n, (ast.Pass, ast.Global, ast.Nonlocal, ast.Import, ast.ImportFrom, ast.FunctionDef))]
lines = sorted({n.lineno for n in stm}); cov = [l for l in lines if l in hit]
# mutants
class Mut(ast.NodeTransformer):
    def __init__(s, target, mode): s.target = target; s.mode = mode
    def generic_visit(s, node):
        if getattr(node, '_id', None) == s.target:
            if s.mode == 'del': return ast.copy_location(ast.Pass(), node)
            n2 = copy.copy(node); n2.test = ast.copy_location(ast.Constant(s.mode == 'true'), node.test); return super().generic_visit(n2) if False else n2
        return super().generic_visit(node)
muts = []
for i, n in enumerate(stm):
    n._id = i
    if isinstance(n, (ast.Assign, ast.AugAssign, ast.Expr, ast.AnnAssign, ast.Delete, ast.Break, ast.Continue)): muts.append((i, 'del', n))
    elif isinstance(n, ast.If): muts.append((i, 'false', n)); muts.append((i, 'true', n))
killed = 0; surv = []; t0 = time.time(); skipped = 0
for i, mode, n in muts:
    if time.time() - t0 > 150: skipped += 1; continue
    t2 = Mut(i, mode).visit(copy.deepcopy(tree)); ast.fix_missing_locations(t2)
    # deepcopy loses nothing: _id attributes are copied with the nodes
    r = run(t2, allc, base=base)
    if r is False or r is None: killed += 1
    else: surv.append([n.lineno, mode, ast.get_source_segment(src, n).split('\n')[0][:90]])
uo = len(set(base)); ident = sum(1 for c, o in zip(allc, base) if isinstance(c, str) and c == o)
print(json.dumps({'cases': len(allc), 'hidden': len(sets[0]), 'uniq_out': uo, 'identity': ident, 'lines': len(lines), 'covered': len(cov), 'mutants': len(muts) - skipped,
                  'killed': killed, 'skipped': skipped, 'base_s': round(bt, 2), 'surv': surv[:40]}))
EOF
cat > effrun.py <<'EOF'
import sys, concurrent.futures as F
from common import *
def one(n):
    out = R / 'eff' / (n + '.json')
    if out.exists(): return json.loads(out.read_text())
    kind = 'ps' if n.startswith('ps-') else 'sed'
    try:
        p = subprocess.run(['docker', 'run', '--rm', '--network', 'none', '--memory', '4g', '--cpus', '1', '-v', f'{R}/cand/{n}/tests:/t:ro', '-v', f'{R}/effsrc:/e:ro',
                            '-w', '/t', '-e', 'PYTHONDONTWRITEBYTECODE=1', BASE, 'python3', '/e/effprobe.py', kind], capture_output=True, text=True, timeout=400)
        j = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as e:
        j = {'error': repr(e)[:200]}
    j['name'] = n; out.write_text(json.dumps(j)); return j
if __name__ == '__main__':
    names = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    with F.ThreadPoolExecutor(int(sys.argv[2])) as ex:
        for j in ex.map(one, names):
            print(j['name'], j.get('error') or (j['lines'], j['covered'], j['mutants'], j['killed']), flush=True)
EOF
printf "resolve-subprogram-call-arguments\nsnmp-community-deferred\nps-alternating-column-skip\nzone-pick-reallocation\n" > /tmp/e0.txt; python3 effrun.py /tmp/e0.txt 4; python3 -c "
import json
for n in ['resolve-subprogram-call-arguments','snmp-community-deferred','ps-alternating-column-skip']:
    j=json.load(open('/work/forge/eff/'+n+'.json')); print(n, {k:j[k] for k in j if k!='surv'}); print('  surv', j.get('surv',[])[:8])
"