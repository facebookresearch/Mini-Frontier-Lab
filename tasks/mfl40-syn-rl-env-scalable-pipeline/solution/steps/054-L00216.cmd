cd /work/forge && cat > admit.py <<'EOF'
"""Admission: run the harness's check_tasks.sh on exact copies; record (name, content hash, admitted)."""
import sys, time, subprocess
from common import *
def thash(t):
    hh = hashlib.sha256()
    for p in sorted(Path(t).rglob('*')):
        if p.is_file(): hh.update(str(p.relative_to(t)).encode()); hh.update(p.read_bytes())
    return hh.hexdigest()[:20]
LEDGER = R / 'adm' / 'ledger.jsonl'
def ledger():
    d = {}
    if LEDGER.exists():
        for l in LEDGER.read_text().splitlines():
            try: j = json.loads(l); d[(j['name'], j['hash'])] = j
            except Exception: pass
    return d
def run(names, workers=32, src=None):
    src = src or (R / 'cand'); led = ledger()
    todo = [n for n in names if (src / n / 'instruction.md').exists() and (n, thash(src / n)) not in led]
    if not todo: return led
    b = R / 'adm' / ('b' + str(int(time.time() * 1000))); (b / 'tasks').mkdir(parents=True)
    hs = {}
    for n in todo:
        shutil.copytree(src / n, b / 'tasks' / n); hs[n] = thash(b / 'tasks' / n)
    subprocess.run(['bash', '/app/harness/check_tasks.sh', str(b / 'tasks'), '', str(workers)], capture_output=True, timeout=3600)
    try: res = json.loads((b / 'check_results/results.json').read_text())
    except Exception: res = []
    fmt = {}
    try:
        for l in (b / 'check_results/format.jsonl').read_text().splitlines():
            j = json.loads(l); fmt[j['task']] = j['errors']
    except Exception: pass
    with open(LEDGER, 'a') as f:
        for r in res:
            n = r['task']; ok = bool(r.get('admitted')) and not fmt.get(n)
            f.write(json.dumps({'name': n, 'hash': hs.get(n), 'admitted': ok, 'oracle': r.get('oracle'), 'nop': r.get('nop'), 'err': (r.get('error') or '')[:200], 'fmt': fmt.get(n), 't': time.time()}) + '\n')
    shutil.rmtree(b, ignore_errors=True)
    return ledger()
if __name__ == '__main__':
    names = [l.strip() for l in open(sys.argv[1]) if l.strip()] if len(sys.argv) > 1 and sys.argv[1] != '-' else sorted(p.name for p in (R / 'cand').iterdir())
    led = run(names, int(sys.argv[2]) if len(sys.argv) > 2 else 32)
    ok = sum(1 for n in names if any(k[0] == n and v['admitted'] for k, v in led.items()))
    print('admitted', ok, 'of', len(names))
EOF
(time python3 admit.py - 48) 2>&1 | tail -4; tail -1 logs/psbriefs1.log; wc -l briefs/ps1.txt 2>/dev/null