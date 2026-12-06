cd /work/forge && python3 - <<'EOF'
import json
t=json.load(open('samp/s0/run/snmp-community-deferred--seed-1/trajectory.json'))
print(type(t), list(t.keys())[:20] if isinstance(t,dict) else len(t))
for k,v in t.items():
    if k!='messages': print(k, str(v)[:400])
ms=t.get('messages',[])
print(len(ms))
for m in ms[2:6]:
    print(m.get('role'), list(m.keys()), str(m.get('content'))[:300].replace('\n',' '), str(m.get('tool_calls'))[:300])
EOF