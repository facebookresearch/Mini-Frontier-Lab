"""Own-judge table: acceptance by method, text version (number of fixes applied before the verdict) and coverage class;
plus a keyword categorisation of the findings.   python3 jtab.py [--snap dir] [--examples N]"""
import json, collections, re, sys
from pathlib import Path
ROOT=Path('/tmp/forge')
snap=ROOT/(sys.argv[sys.argv.index('--snap')+1] if '--snap' in sys.argv else 'prune')
def method(slug):
    try: m=json.loads((ROOT/'meta'/f'{slug}.json').read_text()).get('method')
    except Exception: m=None
    return {'raw_a1':'A1','raw_a2':'A2','raw_a3':'A3','rawperf':'perf','rawplan':'plan'}.get(m,m or '?')
def klass(slug):
    if method(slug)=='plan': return 'plan'
    try: pr=json.loads((snap/f'{slug}.json').read_text())
    except Exception: return 'nocov'
    s=pr['status']
    if s in ('covered','perf-uncovered'):
        if pr.get('mined'): return 'mined'
        return 'covered-pass' if (pr.get('full_before') or 0)>0 else 'covered-nopass'
    if s in ('pruned','p2-pruned'): return 'pruned'
    return s
recs=collections.defaultdict(list)
for f in sorted((ROOT/'judge').glob('*.json')):
    try: r=json.loads(f.read_text())
    except Exception: continue
    if r.get('ok') is None: continue
    recs[r['slug']].append(r)
# text version = number of distinct idg seen so far in round order
bym=collections.defaultdict(lambda:[0,0]); byc=collections.defaultdict(lambda:[0,0]); cats=collections.Counter(); nf=0; ex=[]
CAT=[('error text / exit status',r'error (message|string|text)|stderr|exit (code|status)|message'),
     ('ordering / tie-break',r'order|sort|tie'),
     ('rounding / numeric format',r'round|decimal|precision|float|format'),
     ('reference contradicts the text',r'contradict|but (the )?reference|reference (does|uses|treats|ignores|allows|returns|computes|actually)|instruction (says|states)'),
     ('unstated default / edge behaviour',r'not (stated|specified|mentioned|defined|described)|unspecified|unstated|silent|does not (say|state|specify|mention|define)'),
     ('input shape never described',r'input (shape|format)|field|key|column|schema')]
for slug,rs in recs.items():
    rs.sort(key=lambda r:int(r['round']))
    seen=[]; 
    for r in rs:
        if r['idg'] not in seen: seen.append(r['idg'])
        v=len(seen)-1
        k=(method(slug),'text v%d'%min(v,2)); bym[k][0]+=1; bym[k][1]+=1 if r['ok'] else 0
    last=rs[-1]; k=(klass(slug),); byc[k][0]+=1; byc[k][1]+=1 if last['ok'] else 0
    first=rs[0]
    if not first['ok']:
        for it in (first.get('issues') or []):
            nf+=1; t=str(it).lower()
            for name,rx in CAT:
                if re.search(rx,t): cats[name]+=1
            if len(ex)<400: ex.append((slug,str(it)))
print("method/text-version: judged accepted")
for k,v in sorted(bym.items()): print(" ",*k,v[0],v[1])
print("class (latest verdict): judged accepted")
for k,v in sorted(byc.items()): print(" ",*k,v[0],v[1])
print("first-text findings",nf,"categories (a finding can match several):")
for k,v in cats.most_common(): print("  %-36s %d"%(k,v))
if '--examples' in sys.argv:
    import random; random.seed(5); n=int(sys.argv[sys.argv.index('--examples')+1])
    for slug,it in random.sample(ex,min(n,len(ex))): print("EX",slug,"|",it[:420])
