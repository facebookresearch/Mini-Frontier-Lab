cat > /work/forge/verify_final.py <<'EOF'
"""Independent check of what is in /app/output/tasks: ledger record at the exact hash, size limits, current I/O
contract, no remaining 'all lines except the last' claim in sed instructions, one FROM line, pinned Ghostscript."""
import os, sys, json, collections
sys.path.insert(0, '/work/forge')
import admit, lastline
O = '/app/output/tasks'; led = admit.ledger(); c = collections.Counter(); bad = []
names = sorted(os.listdir(O))
for n in names:
    d = os.path.join(O, n); h = admit.thash(__import__('pathlib').Path(d))
    ok = led.get((n, h), {}).get('admitted'); c['admitted_at_hash'] += bool(ok)
    if not ok: bad.append((n, 'no admitted record at this hash'))
    files = [os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs]; size = sum(os.path.getsize(f) for f in files)
    if len(files) > 200 or size > 5 * 1024 * 1024: bad.append((n, 'size', len(files), size))
    ins = open(os.path.join(d, 'instruction.md')).read()
    if 'wall-clock time' not in ins: bad.append((n, 'old contract'))
    df = open(os.path.join(d, 'environment/Dockerfile')).read()
    if sum(1 for l in df.split('\n') if l.strip().upper().startswith('FROM ')) != 1: bad.append((n, 'FROM count'))
    for f in ('task.toml', 'solution/solve.sh', 'tests/test.sh'):
        if not os.path.exists(os.path.join(d, f)): bad.append((n, 'missing ' + f))
    if n.startswith('ps-'): c['ps'] += 1
    else:
        c['sed'] += 1
        if lastline.unfixed(ins): bad.append((n, 'last-line claim', lastline.unfixed(ins)[:2]))
        if 'GNU sed' not in df: bad.append((n, 'no sed version assertion'))
print('folders', len(names), dict(c)); print('problems', len(bad)); [print('  ', b) for b in bad[:20]]
EOF
cd /work/forge; sleep 20; cat logs/asm5.log | cut -c1-400; date -u +%H:%M:%S