cd /work/forge && cat > sedlane.py <<'EOF'
import sys, threading, concurrent.futures as F
from common import *
from api import ask, strip_fences
from sedcompile import compile_tape
SEDIO = """## Deliverable

Write one self-contained GNU sed 4.9 script to `/work/filter.sed`. It is run as

    LC_ALL=C /usr/bin/sed --sandbox -E -n -f /work/filter.sed

with one document on standard input; it must write the transformed document to standard output and exit with status 0. The script receives no arguments, no helper programs and no other files (`--sandbox` rejects the `e`, `r` and `w` commands).

The exact required behaviour is the function `rewrite(text)` in `/work/model.py` (Python 3.12, standard library only): for every input document the script's standard output must equal the string `rewrite` returns for that document, byte for byte, including tabs, spaces, blank lines and the final newline. The description above summarises the policy; wherever it is less detailed than the code, `rewrite` is the definition.

The script is checked on hidden documents. Every document is either empty (the output is then empty) or consists of LF-terminated lines of printable ASCII characters (0x20-0x7E) and tabs: at most 1,600 lines, at most 4,096 bytes per line excluding the LF, at most 192 KiB in total. `rewrite` defines the result for every such document. The script may use at most 10 CPU seconds per document. `/work/example.txt` is one input document and `/work/example-result.txt` is its expected output."""
VERIFY = """import sys
from tapecheck import native
import model, fixtures
bad = 0
for i, s in enumerate(fixtures.cases(714392)):
    try:
        got = native('/work/filter.sed', s)
    except Exception as e:
        print('document', i, 'error', repr(e)[:300]); bad += 1; continue
    if got != model.rewrite(s):
        print('document', i, 'output differs'); bad += 1
print('bad', bad)
sys.exit(1 if bad else 0)
"""
SYS = (R / 'sed.prompt').read_text()
gate = threading.Semaphore(48)
def build(s, src):
    d = R / 'stage' / s; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    doc, pub, prog, fixtures, ir = compile_tape(src)
    for name, body in [('model.py', pub), ('filter.sed', prog), ('fixtures.py', fixtures)]: wr(d / name, body)
    shutil.copy(R / 'tapecheck.py', d / 'tapecheck.py'); shutil.copy(R / 'tape_capture.py', d / 'capture.py')
    with gate:
        z = docker_run(d, ['python3', '/src/capture.py'])
    if z.returncode: raise ValueError(z.stderr.decode(errors='replace')[-1500:])
    cap = json.loads(z.stdout); sample = cap.pop('example')
    t = R / 'cand' / s; shutil.rmtree(t, ignore_errors=True)
    pu = t / 'environment/work'; te = t / 'tests'
    wr(t / 'instruction.md', doc.strip() + '\n\n' + SEDIO + '\n'); wr(t / 'task.toml', TOML)
    for dst in [pu / 'model.py', te / 'model.py']: wr(dst, pub)
    wr(pu / 'example.txt', sample[0]); wr(pu / 'example-result.txt', sample[1]); wr(te / 'fixtures.py', fixtures)
    shutil.copy(R / 'tapecheck.py', te / 'tapecheck.py'); wr(te / 'verify.py', VERIFY); wr(te / 'test.sh', TEST, 0o755)
    wr(t / 'solution/solve.sh', "#!/bin/sh\nset -eu\ncat > /work/filter.sed <<'NATIVE_SED_CODE'\n" + prog + "NATIVE_SED_CODE\nchmod 0644 /work/filter.sed\n", 0o755)
    wr(t / 'environment/Dockerfile', 'FROM ' + BASE + '\nWORKDIR /work\nCOPY work/ /work/\n')
    cap.update(method='sed', ir=ir, rawhash=h(src), sedlines=prog.count('\n'), modellines=pub.count('\n'))
    js(R / 'meta' / (s + '.json'), cap); return cap
def one(it):
    s, area, b = it; p = R / 'raw' / (s + '.py'); err = ''
    if (R / 'cand' / s).exists(): return
    for a in range(3):
        try:
            if a == 0 and p.exists(): src = p.read_text()
            else:
                msg = 'Write the complete module for ' + s + '. Domain brief (' + area + '): ' + b
                if p.exists() and err: msg += '\nRepair this prior module after a real compiler/execution failure. Preserve the core project and coverage.\n' + p.read_text() + '\nFailure:\n' + err
                txt, fin, _ = ask(SYS, msg, max_tokens=11000, temperature=0.56 if not a else 0.3)
                src = strip_fences(txt); compile(src, s, 'exec'); p.write_text(src)
            print('SED', s, build(s, src), flush=True); return
        except Exception as z:
            err = traceback.format_exc()[-1700:]; wr(R / 'err' / s / f'try{a}', err); print('SEDERR', s, a, repr(z)[:150].replace('\n', ' '), flush=True)
if __name__ == '__main__':
    items = [l.rstrip('\n').split('|', 2) for l in open(sys.argv[1]) if l.count('|') >= 2]
    lo, hi = int(sys.argv[2]), int(sys.argv[3])
    with F.ThreadPoolExecutor(int(sys.argv[4])) as ex: list(ex.map(one, items[lo:hi]))
EOF
(time python3 sedlane.py briefs/sed1.txt 0 6 6) 2>&1 | cut -c1-330 | tail -20