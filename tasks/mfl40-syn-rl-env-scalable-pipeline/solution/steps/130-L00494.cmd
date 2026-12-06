cd /work/forge && python3 - <<'EOF'
import json,glob,collections
c=collections.Counter()
for p in glob.glob('/work/forge/spec/*.json'):
    j=json.load(open(p)); k='ps' if j['name'].startswith('ps-') else 'sed'
    c[(k,'clean' if not j['false'] else 'flagged', 'deg' if j['degenerate'] else '')]+=1
for k,v in sorted(c.items()): print(k,v)
EOF