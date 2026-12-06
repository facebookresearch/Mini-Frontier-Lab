cd /work/forge && wc -l < logs/eff1.log && python3 - <<'EOF'
import json,glob
rows=[]
for p in glob.glob('/work/forge/eff/*.json'):
    j=json.load(open(p)); rows.append(j)
err=[j for j in rows if 'error' in j]; ok=[j for j in rows if 'error' not in j]
print('done',len(rows),'errors',len(err), [ (j['name'],j['error'][:60]) for j in err[:5]])
import statistics
def q(v): v=sorted(v); return [v[int((len(v)-1)*x)] for x in (0,.1,.25,.5,.75,.9,1)]
for kind in ('sed','ps'):
    k=[j for j in ok if j['name'].startswith('ps-')==(kind=='ps')]
    if not k: continue
    print(kind,len(k),'killed q',q([j['killed'] for j in k]),'covfrac q',[round(x,2) for x in q([j['covered']/max(1,j['lines']) for j in k])],'killfrac q',[round(x,2) for x in q([j['killed']/max(1,j['mutants']) for j in k])])
    for thr in (10,15,20,25,30,40): print('   killed>=',thr, sum(1 for j in k if j['killed']>=thr), ' and cov>=0.9:', sum(1 for j in k if j['killed']>=thr and j['covered']/max(1,j['lines'])>=0.9))
s1=open('/work/forge/samp/l1.txt').read().split()
for n in s1+['snmp-community-deferred']:
    try:
        j=json.load(open(f'/work/forge/eff/{n}.json')); print(n, j.get('lines'),j.get('covered'),j.get('mutants'),j.get('killed'),'uniq',j.get('uniq_out'),'ident',j.get('identity'),'/',j.get('cases'))
    except Exception as e: print(n,'-')
EOF