#!/usr/bin/env python3
"""Information only: drop the 'cut' error rows of draws < N from <dir>/phase1.jsonl (backup: phase1.jsonl.cut) so that a
later fast_eval run with --samples N finishes those draws.  Rows of real draws are kept untouched.
usage: uncut.py <fast_eval out dir> <N>"""
import json, os, sys
d, n = sys.argv[1], int(sys.argv[2])
src = os.path.join(d, 'phase1.jsonl'); bak = src + '.cut'; tmp = src + '.tmp'
kept = dropped = 0
with open(src) as f, open(tmp, 'w') as g:
    for line in f:
        try: r = json.loads(line)
        except Exception: continue
        if 'error' in r and str(r.get('error', '')).startswith('cut') and int(r['key'].rsplit('#', 1)[1]) < n: dropped += 1; continue
        g.write(line); kept += 1
if not os.path.exists(bak): os.replace(src, bak)
os.replace(tmp, src)
print(json.dumps({'dir': d, 'kept_rows': kept, 'dropped_cut_rows': dropped}))
