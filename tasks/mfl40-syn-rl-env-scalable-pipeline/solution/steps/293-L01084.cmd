cd /work/forge && python3 - <<'EOF'
p = 'finalize.py'; s = open(p).read()
old = """        if f2 and len(f2) <= 2:
            r2 = __import__('trim').trimmed(tk, [f['quote'] for f in f2])
            if r2 and len(r2[0].split()) >= 150 and r2[0].startswith('#'): tk = r2[0]; wr(t2m, str(r2[1]))
"""
assert old in s
new = """        # a flagged quote that is the "all lines except the last" claim is already repaired by lastline.fix above
        qs = [f['quote'] for f in f2 if s.startswith('ps-') or not __import__('lastline').unfixed(f['quote'])]
        if f2 and not qs: wr(t2m, '0')
        elif qs and len(qs) <= 2:
            r2 = __import__('trim').trimmed(tk, qs)
            if r2 and len(r2[0].split()) >= 150 and r2[0].startswith('#'): tk = r2[0]; wr(t2m, str(r2[1]))
"""
s = s.replace(old, new); open(p, 'w').write(s)
EOF
python3 - <<'EOF'
import sys; sys.path.insert(0, '/work/forge')
import finalize
from common import R
n = 'row-count-tracking-with-group-aliases'
print(finalize.final_folder(n), (R / 'trim2' / (n + '.txt')).exists())
EOF
cd /work/forge; grep -c "^REAUD " logs/reaud3.log; awk '/^REAUD /{c[$3>0]++} END{print "clean", c[0], "flagged", c[1]}' logs/reaud3.log; date -u +%H:%M:%S