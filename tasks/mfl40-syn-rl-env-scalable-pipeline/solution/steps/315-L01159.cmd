cd /work/forge && timeout 60 python3 stats.py 2>/dev/null | python3 -c "
import json,sys
sys.path.insert(0,'/work/forge')
import assemble as A
j=json.load(sys.stdin)
lo=[0,0,0]; hi=[0,0,0]; rows=[]
for s in ('s0','s1','s2','s3'):
    for t,r in j['samples'][s]['tasks'].items():
        k=A.killed(t); n=r['_n']; sv=r.get('resolved',0)
        g=lo if k<33 else hi; g[0]+=1; g[1]+=n; g[2]+=sv; rows.append((k,t,s,sv,n))
for r in sorted(rows): print(r)
print('killed<33: tasks %d ended %d solved %d | killed>=33: tasks %d ended %d solved %d' % (*lo,*hi))
"; date -u +%H:%M:%S