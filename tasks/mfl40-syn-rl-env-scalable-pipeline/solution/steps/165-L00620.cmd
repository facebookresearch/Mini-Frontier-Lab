cd /work/forge && python3 trajstat.py samp/s1/run | grep -v "{}" | grep -v resolve-sub | cut -c1-150; python3 trajstat.py samp/s2/run | grep -v "{}" | cut -c1-150; python3 - <<'EOF'
import json
t=json.load(open('/work/forge/samp/s2/run/ps-alternating-row-pattern--seed-2/trajectory.json'))
msgs=t['messages'] if isinstance(t,dict) else t
print(len(msgs))
for i,m in enumerate(msgs[-14:],len(msgs)-14):
    role=m.get('role'); c=m.get('content') or ''
    if isinstance(c,list): c=' '.join(x.get('text','') for x in c if isinstance(x,dict))
    if role=='assistant':
        tc=m.get('tool_calls') or []
        cmd=' | '.join((x.get('function',{}).get('arguments','') or '')[:90].replace('\n',' ') for x in tc)
        print(f' {i} A len={len(c)} :: {c.strip()[:230]!r} CALLS: {cmd[:200]}')
    else:
        print(f' {i} {role[0].upper()} len={len(c)} :: {c[:200]!r}')
EOF