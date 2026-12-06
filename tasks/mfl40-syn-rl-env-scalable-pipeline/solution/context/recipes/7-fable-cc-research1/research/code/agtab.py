"""Agent attempt table by run and coverage class.  python3 agtab.py [--snap prune_snap_pre_mine]"""
import json, collections, sys
from pathlib import Path
ROOT=Path('/tmp/forge')
snap=ROOT/(sys.argv[sys.argv.index('--snap')+1] if '--snap' in sys.argv else 'prune')
meta={}
def method(slug):
    m=None
    try: m=json.loads((ROOT/'meta'/f'{slug}.json').read_text()).get('method')
    except Exception: pass
    return {'raw_a1':'A1','raw_a2':'A2','raw_a3':'A3','rawperf':'perf','rawplan':'plan'}.get(m,m or '?')
def klass(slug):
    try: pr=json.loads((snap/f'{slug}.json').read_text())
    except Exception: return 'nocov'
    s=pr['status']
    if s in ('covered','perf-uncovered'):
        if pr.get('mined'): return 'mined-pass' if (pr.get('full_before') or 0)>0 else 'mined-nopass'
        return 'covered-pass' if (pr.get('full_before') or 0)>0 else 'covered-nopass'
    if s in ('pruned','p2-pruned'): return s+('-pass' if (pr.get('full_after') or 0)>0 else '-nopass')
    return s
rows=[]
for f in sorted((ROOT/'ag').glob('*.json')):
    try: r=json.loads(f.read_text())
    except Exception: continue
    parts=f.name[:-5].split('.'); r['slug'],r['seed'],r['run']=parts[0],parts[1],parts[2]; rows.append(r)
tab=collections.defaultdict(lambda:[0,0,0,0])
for r in rows:
    k=(r['run'],method(r['slug']),r.get('klass') or klass(r['slug']))
    t=tab[k]; t[0]+=1; t[1]+=1 if r['resolved'] else 0; t[2]+=1 if r['finished_failure'] else 0; t[3]+=1 if not (r['resolved'] or r['finished_failure']) else 0
print("run method class attempts resolved finished_fail other")
for k,v in sorted(tab.items()): print(*k,*v)
tot=collections.defaultdict(lambda:[0,0,0,0])
for k,v in tab.items():
    for i in range(4): tot[k[0]][i]+=v[i]
for k,v in sorted(tot.items()): print("TOTAL",k,*v)
