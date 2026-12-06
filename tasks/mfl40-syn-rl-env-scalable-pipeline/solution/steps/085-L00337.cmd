cd /work/forge && python3 - <<'EOF'
import json
t=json.load(open('samp/s1/run/resolve-subprogram-call-arguments--seed-1/trajectory.json'))
msgs=t['messages'] if isinstance(t,dict) and 'messages' in t else t
print(type(msgs), len(msgs))
for i,m in enumerate(msgs):
    role=m.get('role'); c=m.get('content')
    if isinstance(c,list): c=' '.join(x.get('text','') for x in c if isinstance(x,dict))
    c=c or ''
    tc=m.get('tool_calls')
    s=c[:600].replace('\n','\n   ')
    print(f'--- {i} {role} len={len(c)}'); print('  ',s)
    if tc:
        for x in tc:
            a=x.get('function',{}).get('arguments','')
            print('   CALL', a[:1500])
    if i>14: break
EOF