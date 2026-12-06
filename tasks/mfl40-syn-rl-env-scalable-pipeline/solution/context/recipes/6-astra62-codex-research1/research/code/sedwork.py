from pack import *
from sedcompile import compile_tape
from live import js
SEDIO="""Install a single self-contained GNU sed 4.9 script at `/work/filter.sed`. The pipeline executes `LC_ALL=C /usr/bin/sed --sandbox -E -n -f /work/filter.sed` with one document on standard input. Emit the transformed document on standard output and exit successfully. No arguments, helper programs or external files are supplied to the script.

The authoritative text policy is `rewrite(text)` in the supplied `/work/model.py`; compare output bytes exactly, including tabs, spaces, blank lines and the final LF. Empty input produces empty output. Nonempty inputs consist of printable ASCII and tabs in LF-terminated lines, at most 1,600 lines, 4,096 bytes per line excluding LF, 192 KiB total. The pipeline allows 10 CPU seconds per supplied document; outputs are at most 2 MiB. See `/work/example.txt` and `/work/example-result.txt` for a worked transformation."""
def build(s,src):
    d=R/'tapes/stage'/s;d.mkdir(exist_ok=True);doc,pub,prog,fixtures,ir=compile_tape(src)
    for name,body in [('model.py',pub),('filter.sed',prog),('fixtures.py',fixtures)]:wr(d/name,body)
    shutil.copy(R/'tapecheck.py',d/'tapecheck.py');shutil.copy(R/'tape_capture.py',d/'capture.py')
    z=subprocess.run(['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=700m','--pids-limit=32','--tmpfs','/tmp:rw,size=20m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(d)+':/src:ro',BASE,'python3','/src/capture.py'],capture_output=True,timeout=95)
    if z.returncode:raise ValueError(z.stderr.decode(errors='replace')[-1200:])
    cap=json.loads(z.stdout);sample=cap.pop('example')
    with tempfile.TemporaryDirectory(dir=R/'work') as tmp:
        t=Path(tmp)/'task';pu=t/'environment/work';te=t/'tests'
        wr(t/'instruction.md',doc+'\n\n'+SEDIO+'\n');wr(t/'task.toml',TOML)
        for dst in [pu/'model.py',te/'model.py']:wr(dst,pub)
        wr(pu/'example.txt',sample[0]);wr(pu/'example-result.txt',sample[1]);wr(te/'fixtures.py',fixtures);shutil.copy(R/'tapecheck.py',te/'tapecheck.py')
        wr(te/'verify.py',"from tapecheck import native\nimport model,fixtures\nfor i,s in enumerate(fixtures.cases(714392)):\n    if native('/work/filter.sed',s)!=model.rewrite(s):raise ValueError(f'document {i} output differs')\n");wr(te/'test.sh',TEST,0o755)
        wr(t/'solution/solve.sh',"#!/bin/sh\nset -eu\ncat > /work/filter.sed <<'NATIVE_SED_CODE'\n"+prog+"NATIVE_SED_CODE\nchmod 0644 /work/filter.sed\n",0o755)
        wr(t/'environment/Dockerfile','FROM '+BASE+'\nWORKDIR /work\nCOPY work/ /work/\n')
        sz=sum(p.stat().st_size for p in t.rglob('*') if p.is_file())
        if sz>4550000:raise ValueError('size cap')
        t.rename(R/'candidates'/s)
    cap.update(method='sed',ir_size=ir,size=sz,rawhash=h(src));js(R/'meta'/(s+'.json'),cap);return cap
