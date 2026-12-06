cd /work/forge && for n in $(cat samp/l1.txt) snmp-community-deferred; do python3 - "$n" <<'EOF'
import json,sys
n=sys.argv[1]
m=json.load(open(f'/work/forge/meta/{n}.json'))
print(n, {k:m[k] for k in m if k in('ir','sedlines','modellines','unique_inputs','unique_outputs','small_agreement','changed')})
EOF
done; python3 - <<'EOF'
import json,glob,collections
irs=[]
for p in glob.glob('/work/forge/meta/*.json'):
    m=json.load(open(p))
    if 'ir' in m and isinstance(m['ir'],int): irs.append(m['ir'])
irs.sort()
import statistics
print(len(irs), 'ir quantiles', [irs[int(len(irs)*q)] for q in (0,0.1,0.25,0.5,0.75,0.9,0.99)])
EOF