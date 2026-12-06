cd /work/forge && python3 - <<'EOF'
p = 'assemble.py'; s = open(p).read()
old = "        if len(j['false']) <= finalize.MAXDEL and (R / 'cand' / j['name']).exists() and eff_ok(j['name']): out.append(j['name'])"
assert old in s
s = s.replace(old, "        if len(j['false']) <= finalize.MAXDEL and (R / 'cand' / j['name']).exists() and eff_ok(j['name']) and j['name'] not in EXCL: out.append(j['name'])")
s = s.replace("def eligible():", "# tasks the 27B solved in two or more of my own attempts (samples s1-s3): not delivered\nEXCL = {'merge-multi-line-observation', 'resolve-subprogram-call-arguments'}\ndef eligible():", 1)
open(p, 'w').write(s)
EOF
python3 -c "
import sys; sys.path.insert(0,'/work/forge'); import assemble; print(len(assemble.eligible()))"; timeout 60 python3 stats.py 2>/dev/null | python3 -c "
import json,sys
j=json.load(sys.stdin)
for s,v in j['samples'].items():
    print(s, 'running', v.get('running'))
    for t,r in v['tasks'].items(): print('   ', t, {k:x for k,x in r.items() if not k.startswith('_')}, 'min/attempt', round(r['_sec']/max(1,r['_n'])/60))
"; date -u +%H:%M:%S