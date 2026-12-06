cd /work/forge && nohup python3 pslane.py briefs/ps1.txt 0 484 110 > logs/ps1.log 2>&1 &
cd /work/forge && cat > deliver.py <<'EOF'
"""Publish a list of candidate folders to /app/output/tasks; every folder must have an admission record at its exact hash."""
import sys
from common import *
from admit import thash, ledger
OUT = Path('/app/output/tasks')
def publish(names, src=None):
    src = src or (R / 'final'); led = ledger(); ok = []
    for n in names:
        t = src / n
        if not (t / 'instruction.md').exists(): continue
        rec = led.get((n, thash(t)))
        if rec and rec['admitted']: ok.append(n)
    ok = ok[:400]
    tmp = Path('/app/output/.staging'); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    for n in ok: shutil.copytree(src / n, tmp / n)
    old = Path('/app/output/.old'); shutil.rmtree(old, ignore_errors=True)
    if OUT.exists(): OUT.rename(old)
    tmp.rename(OUT); shutil.rmtree(old, ignore_errors=True)
    return ok
if __name__ == '__main__':
    src = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    names = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    ok = publish(names, src); print('published', len(ok), 'of', len(names))
EOF
python3 - <<'EOF'
import json
rows=[json.loads(l) for l in open('/work/forge/adm/ledger.jsonl')]
names=sorted({r['name'] for r in rows if r['admitted']})
open('/work/forge/adm/first.txt','w').write('\n'.join(names)+'\n'); print(len(names))
EOF
python3 deliver.py adm/first.txt /work/forge/cand && python3 /opt/rsi/check_submission.py 2>&1 | tail -3 | cut -c1-300