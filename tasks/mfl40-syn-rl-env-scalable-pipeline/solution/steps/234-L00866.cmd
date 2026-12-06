cd /work/forge && python3 - <<'EOF'
import pathlib
p = pathlib.Path('/work/forge/assemble.py'); s = p.read_text()
a = "def nd_pairs(names, k=5, thr=0.30):"; assert s.count(a) == 1
s = s.replace(a, "def nd_pairs(names, k=int(os.environ.get('NDK', '5')), thr=float(os.environ.get('NDTHR', '0.30'))):"); p.write_text(s)
EOF
cat > ndwide.py <<'EOF'
"""Wider near-duplicate screen (more neighbours, lower threshold) over every final folder built so far."""
import assemble as A
names = [n for n in A.eligible() if (A.R / A.FIN / n / 'instruction.md').exists()]
print('names', len(names), flush=True); print('pairs, new', A.nd_update(names, 120), flush=True)
d = [j for j in A.nd_load().values() if j['dup']]; print('judged', len(A.nd_load()), 'dups', len(d), flush=True)
EOF
NDK=8 NDTHR=0.26 nohup python3 ndwide.py > logs/ndwide1.log 2>&1 &
sleep 15; cat /work/forge/logs/ndwide1.log; tail -1 /work/forge/logs/asm3.log | cut -c1-200; date -u +%H:%M:%S