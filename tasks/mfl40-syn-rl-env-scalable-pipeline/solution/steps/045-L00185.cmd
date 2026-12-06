cd /work/forge && python3 - <<'EOF'
import json
t=json.load(open('samp/s0/run/snmp-community-deferred--seed-2/trajectory.json'))
ms=t['messages']
print(len(ms))
for m in ms[4:]:
    r=m.get('reasoning_content') or ''
    c=m.get('content') or ''
    print(m.get('role'), 'reasoning', len(r), 'content', len(str(c)), 'tc', len(json.dumps(m.get('tool_calls') or '')))
    if m.get('role')=='user': print(str(c)[:300])
    if m.get('role')=='assistant': print('R-tail:', r[-600:].replace('\n',' '))
EOF