cd /work/forge && nohup python3 sedlane.py briefs/sed2.txt 0 900 150 > logs/sed2.log 2>&1 & 
cd /work/forge && cat > pslane.py <<'EOF'
import sys, threading, ast, concurrent.futures as F
from common import *
from api import ask, strip_fences
from irext import patch
from psbackend import program
_extract = patch(); _lock = threading.Lock()
PSIO = """## Deliverable

Write a self-contained PostScript Level 3 file to `/work/layout.ps`. Loading the file must define the procedure `layoutJob`; calling it consumes one job dictionary from the operand stack and leaves exactly one array, the display list, in its place (nothing else added to or removed from the operand stack). The file is loaded and the procedure called by Ghostscript 10.0.0 as

    gs -q -dSAFER -dNODISPLAY -dBATCH -dNOPAUSE -f /work/layout.ps -f -

where standard input pushes the job, calls `layoutJob` and inspects the result. No other files, resources or helper processes are available, and each job may use at most 13 CPU seconds.

The exact required behaviour is the function `evaluate(job)` in `/work/model.py` (Python 3.12, standard library only): for every job the display list must equal the list `evaluate` returns for that job. The description above summarises the policy; wherever it is less detailed than the code, `evaluate` is the definition.

Encoding of values on the PostScript side, for the job and for the result alike: a JSON object is a dictionary whose keys are the ASCII key strings (PostScript string keys, equivalent to the corresponding literal names); a JSON string is a PostScript string; a JSON array is an array; integers are PostScript integers; `true`/`false` are booleans; `null` is the null object. A mark is an array whose first element is the opcode string: `["box", gray, x0, y0, x1, y1]`, `["disc", gray, cx, cy, radius]`, `["stroke", gray, width, [[x, y], ...]]` or `["fill", gray, [[x, y], ...]]`, with integer operands (x grows to the right, y upwards, gray from 0 = black to 255 = white). The result is compared element by element with the expected list: the marks must appear in the same order, every element must have the same PostScript type as described here (strings for opcodes, integers for numbers, arrays for lists) and an equal value.

The procedure is checked on hidden jobs of the same shape as `/work/example.json`; `/work/example-result.json` is the display list expected for that job."""
VERIFY = """import sys, presscheck, model, fixtures
bad = 0
for i, x in enumerate(fixtures.cases(714392)):
    try:
        presscheck.check('/work/layout.ps', x, model.evaluate(x))
    except Exception as e:
        print('job', i, 'failed', repr(e)[:400]); bad += 1
print('bad', bad)
sys.exit(1 if bad else 0)
"""
SYS = (R / 'ir.prompt').read_text() + '\n' + (R / 'presspython.prompt').read_text()
gate = threading.Semaphore(40)
DOCK = (R / 'img/press/Dockerfile').read_text()
def build(s, src):
    with _lock: doc, pub, comp = _extract(src)
    t0 = ast.parse(src); c = next(n for n in t0.body if isinstance(n, ast.FunctionDef) and n.name == 'cases')
    fixtures = 'from model import *\n' + '\n'.join('from model import ' + n.name for n in ast.parse(pub).body if isinstance(n, ast.FunctionDef) and n.name.startswith('_')) + '\n' + ast.get_source_segment(src, c) + '\n'
    prog = program(comp)
    d = R / 'stage' / s; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    for name, body in [('model.py', pub), ('layout.ps', prog), ('fixtures.py', fixtures)]: wr(d / name, body)
    shutil.copy(R / 'presscheck.py', d / 'presscheck.py'); shutil.copy(R / 'press_capture.py', d / 'capture.py')
    with gate: z = docker_run(d, ['python3', '/src/capture.py'], image='forge-press', timeout=240)
    if z.returncode: raise ValueError(z.stderr.decode(errors='replace')[-1500:])
    cap = json.loads(z.stdout); ex = cap.pop('example')
    t = R / 'cand' / s; shutil.rmtree(t, ignore_errors=True); pu = t / 'environment/work'; te = t / 'tests'
    wr(t / 'instruction.md', doc.strip() + '\n\n' + PSIO + '\n'); wr(t / 'task.toml', TOML)
    for dst in [pu / 'model.py', te / 'model.py']: wr(dst, pub)
    for nm, v in zip(('example.json', 'example-result.json'), ex): wr(pu / nm, json.dumps(v, indent=2, ensure_ascii=True) + '\n')
    wr(te / 'fixtures.py', fixtures); shutil.copy(R / 'presscheck.py', te / 'presscheck.py'); wr(te / 'verify.py', VERIFY); wr(te / 'test.sh', TEST, 0o755)
    wr(t / 'solution/solve.sh', "#!/bin/sh\nset -eu\ncat > /work/layout.ps <<'PRINTER_PROC_END'\n" + prog + "PRINTER_PROC_END\nchmod 0644 /work/layout.ps\n", 0o755)
    wr(t / 'environment/Dockerfile', DOCK + 'WORKDIR /work\nCOPY work/ /work/\n')
    cap.update(method='ps', ir=len(comp.i), rawhash=h(src), pslines=prog.count('\n'), modellines=pub.count('\n'))
    js(R / 'meta' / (s + '.json'), cap); return cap
def one(it):
    s, area, b = it; s = 'ps-' + s; p = R / 'raw' / (s + '.py'); err = ''
    if (R / 'cand' / s).exists(): return
    for a in range(3):
        try:
            if a == 0 and p.exists(): src = p.read_text()
            else:
                msg = 'Write the complete module for ' + s + '. Domain brief (' + area + '): ' + b
                if p.exists() and err: msg += '\nRepair this prior module after a real compiler/execution failure. Preserve the core project and coverage.\n' + p.read_text() + '\nFailure:\n' + err
                txt, fin, _ = ask(SYS, msg, max_tokens=13000, temperature=0.56 if not a else 0.3)
                src = strip_fences(txt); compile(src, s, 'exec'); p.write_text(src)
            print('PS', s, build(s, src), flush=True); return
        except Exception as z:
            err = traceback.format_exc()[-1700:]; wr(R / 'err' / s / f'try{a}', err); print('PSERR', s, a, repr(z)[:150].replace('\n', ' '), flush=True)
if __name__ == '__main__':
    items = [l.rstrip('\n').split('|', 2) for l in open(sys.argv[1]) if l.count('|') >= 2]
    lo, hi = int(sys.argv[2]), int(sys.argv[3])
    with F.ThreadPoolExecutor(int(sys.argv[4])) as ex: list(ex.map(one, items[lo:hi]))
EOF
tail -1 logs/psbriefs1.log; wc -l briefs/ps1.txt