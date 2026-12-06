from pathlib import Path
import json,collections,sys,time
from api import ROOT as R
from live import read,digest,method
def classify(r):
    if r.get('category')=='resolved':return 'S'
    if r.get('category')=='unresolved' and (r.get('agent_exit') in ('Submitted','LimitsExceeded') or r.get('agent_exit')=='RepeatedFormatError' and r.get('format_error_at_token_cap')):return 'F'
    return 'U'
from authored_sources import generic,specialist_slugs
def stats():
    rr=collections.defaultdict(collections.Counter)
    for p in (R/'raw').glob('*.txt'):rr[method(p.stem)]['raw']+=1
    for d in ['algebra','transpile','flow','factors','tapes','press','mk','makeplain','amend','amendpy','proof','index','window']:
        for p in (R/d/'raw').glob('*.py'):rr[method(p.stem)]['raw']+=1
    for name in specialist_slugs():
        if not generic(name):rr[method(name)]['raw']+=1
    for p in (R/'meta').glob('*.json'):rr[method(p.stem)]['capture']+=1
    for p in (R/'adm').glob('*.json'):
        a=read(p,{})
        rr[a['method']]['admission n']+=1;rr[a['method']]['admitted']+=int(a['ok'])
    for p in (R/'qa').glob('*.json'):
        a=read(p,{})
        rr[a['m']]['audits']+=1;rr[a['m']]['A+B']+=int(a['ok'])
    for p in (R/'profiles').glob('*/*.json'):
        a=read(p,{});m=method(p.parent.name)
        rr[m]['guards']+=1;rr[m]['guard clear']+=int('total' in a and not a['bad'])
    for p in (R/'ready-meta').glob('*.json'):
        a=read(p,{});rr[a['method']]['resolved audit']+=1;rr[a['method']]['spec ok']+=int(a['ok'])
    for p in (R/'outcomes').glob('*.json'):
        r=read(p,{})
        if 'method' in r:rr[r['method']][classify(r)]+=1
    total=collections.Counter()
    for x in rr.values():total.update(x)
    rr['total']=total;return rr
if __name__=='__main__':
    rr=stats();keys=['raw','capture','admission n','admitted','A+B','audits','guard clear','guards','spec ok','resolved audit','S','F','U']
    print('method '+' '.join(keys))
    for m,x in sorted(rr.items()):print(m,' '.join(str(x[k]) for k in keys))
