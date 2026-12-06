cd /work/forge && python3 - <<'EOF'
import json
for name in ['ps-week-row-wrapping--seed-1','ps-alternating-row-pattern--seed-2']:
    t=json.load(open(f'samp/s2/run/{name}/trajectory.json'))
    msgs=t['messages'] if isinstance(t,dict) else t
    print('=====',name,len(msgs))
    for i,m in enumerate(msgs[2:],2):
        role=m.get('role'); c=m.get('content') or ''
        if isinstance(c,list): c=' '.join(x.get('text','') for x in c if isinstance(x,dict))
        if role=='assistant':
            tc=m.get('tool_calls') or []
            cmd=' | '.join((x.get('function',{}).get('arguments','') or '')[:110].replace('\n',' ') for x in tc)
            print(f' {i} A len={len(c)} :: {c.strip()[:150]!r} CALLS: {cmd[:230]}')
        else:
            print(f' {i} {role[0].upper()} len={len(c)} :: {c[:170]!r}')
EOF