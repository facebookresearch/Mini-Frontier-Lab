cd /work/forge && tail -25 cand/snmp-community-deferred/tests/fixtures.py; cat > effsrc/limprobe.py <<'EOF'
"""Checks the hidden sed documents against the limits the instruction states. Run in the task image, cwd = tests dir."""
import sys, json
sys.path.insert(0, '.')
import fixtures
bad = []; n = 0; mx = [0, 0, 0]
for i, d in enumerate(fixtures.cases(714392)):
    n += 1
    if not isinstance(d, str): bad.append([i, 'not a string']); continue
    if d and not d.endswith('\n'): bad.append([i, 'no final LF'])
    lines = d.split('\n')[:-1] if d else []
    mx[0] = max(mx[0], len(lines)); mx[1] = max([mx[1]] + [len(l.encode()) for l in lines]); mx[2] = max(mx[2], len(d.encode()))
    if len(lines) > 1600: bad.append([i, 'lines'])
    if any(len(l.encode()) > 4096 for l in lines): bad.append([i, 'line bytes'])
    if len(d.encode()) > 192 * 1024: bad.append([i, 'size'])
    if any(not (c == '\t' or ' ' <= c <= '~') for l in lines for c in l): bad.append([i, 'charset'])
print(json.dumps({'docs': n, 'bad': bad[:10], 'max_lines': mx[0], 'max_line_bytes': mx[1], 'max_bytes': mx[2]}))
EOF
cat > limrun.py <<'EOF'
import sys, concurrent.futures as F
from common import *
def one(n):
    out = R / 'lim' / (n + '.json')
    if out.exists(): return json.loads(out.read_text())
    try:
        p = subprocess.run(['docker', 'run', '--rm', '--network', 'none', '--memory', '2g', '-v', f'{R}/cand/{n}/tests:/t:ro', '-v', f'{R}/effsrc:/e:ro', '-w', '/t',
                            '-e', 'PYTHONDONTWRITEBYTECODE=1', BASE, 'python3', '/e/limprobe.py'], capture_output=True, text=True, timeout=200)
        j = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as e: j = {'error': repr(e)[:200]}
    j['name'] = n; out.write_text(json.dumps(j)); return j
if __name__ == '__main__':
    (R / 'lim').mkdir(exist_ok=True)
    names = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith('ps-')]
    with F.ThreadPoolExecutor(64) as ex: res = list(ex.map(one, names))
    bad = [j for j in res if j.get('error') or j.get('bad')]
    print('checked', len(res), 'violations', len(bad)); [print('  ', j['name'], j.get('error') or j['bad'][:3]) for j in bad[:15]]
    ok = [j for j in res if not j.get('error')]
    if ok: print('max lines', max(j['max_lines'] for j in ok), 'max line bytes', max(j['max_line_bytes'] for j in ok), 'max bytes', max(j['max_bytes'] for j in ok))
EOF
ls cand > /tmp/eall4.txt; python3 limrun.py /tmp/eall4.txt 2>&1 | tail -20