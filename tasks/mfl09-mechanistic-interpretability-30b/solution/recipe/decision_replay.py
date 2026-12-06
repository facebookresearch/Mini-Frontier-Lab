"""Recompute the locked choice from paired public outcomes; never read a stock score before final selection."""
import collections,hashlib,json,math,statistics,sys
from pathlib import Path
from ops import C,SHORT,ROOT,X,G,J
from evaluate import readscore,idof,compare
RES=Path('/var/log/rsi/results')
FIELDS=('a','h','x')
def paired(trials,ctrl):
    assert trials.keys()==ctrl.keys()
    ret={}
    for k in FIELDS:
        bins=collections.defaultdict(list)
        for (q,s),z in trials.items():
            if k in z:bins[q].append((s,z[k],ctrl[q,s][k]))
        assert all(len(ls)==2 and ls[0][0]!=ls[1][0] for ls in bins.values())
        a=[];b=[]
        for q in sorted(bins):
            pair=bins[q];a.append((pair[0][1]+pair[1][1])/2);b.append((pair[0][2]+pair[1][2])/2)
        d=[u-v for u,v in zip(a,b)]
        ret[k]=dict(v=statistics.mean(a),ref=statistics.mean(b),d=statistics.mean(d),
            se=statistics.stdev(d)/math.sqrt(len(d)),questions=len(d),n=2*len(d))
    return ret
def agree(a,b):
    for k in FIELDS:
        for fld,val in a[k].items():
            assert math.isclose(val,b[k][fld],rel_tol=0,abs_tol=1e-10),(k,fld,val,b[k][fld])
def scalar(t):
    h,x=t['h'],t['x']
    return (t['a']['v']-1.5*max(0.,-h['d']-.4*h['se'])-25.*max(0.,-x['d']-.35*x['se'])
            -.48*(h['d']+1.50*h['se']<-.045)-.48*(x['d']+1.50*x['se']<-.0025))
def weighted(s,t,w):
    return {k:dict(**{f:(1.-w)*s[k][f]+w*t[k][f] for f in ['v','ref','d']},
        se=math.hypot((1.-w)*s[k]['se'],w*t[k]['se']),n=s[k]['n']+t[k]['n'],questions=s[k]['questions']+t[k]['questions']) for k in FIELDS}
def files(c,n,phase):
    result={}
    for se in ([372,639] if phase=='sc' else [872,1093]):
        for cap in [False,True]:
            i=idof(c,n,phase,se,cap);f=(G if cap else J)/(i+'.jsonl')
            result[i]=hashlib.sha256(f.read_bytes()).hexdigest()
    return result
def run(pilot=False):
    out={};cf_enabled=False
    if not pilot:
        fixed=json.loads((ROOT/'fixed.json').read_text())
        cf_enabled=all((X/f'locked_{c}.json').exists() and (X/f'selected_{c}.json').exists() for c in C)
        assert cf_enabled and set(fixed)==set(C)
    for c in C:
        ps=readscore(c,'prompt','sc')
        if pilot:
            z=readscore(c,'base','sc');r=paired(z,ps);agree(r,compare(z,ps))
            out[c]={'questions':r['a']['questions'],'exact_items':r['x']['questions'],'means':{k:r[k]['v'] for k in FIELDS}}
            continue
        lock=json.loads((X/f'locked_{c}.json').read_text());rec=json.loads((X/f'selected_{c}.json').read_text());prop=rec['protocol']
        assert rec['protocol']==lock['protocol']==json.loads((ROOT/'selection_protocol.json').read_text())
        assert set(lock['order'])==set(rec['screen']) and lock['finalists']==rec['confirmed']
        sc={};cf={};weights={};raw={};merits={};source=files(c,'prompt','sc')
        for n in rec['screen']:
            z=readscore(c,n,'sc');sc[n]=paired(z,ps);agree(sc[n],rec['screen'][n]);agree(sc[n],lock['screen'][n])
            source.update(files(c,n,'sc'))
            if n in rec['confirmed']:raw[n]=z
        order=lock['order'];assert all(scalar(sc[n])+1e-10>=scalar(sc[m]) for n,m in zip(order,order[1:]))
        if not cf_enabled:raise RuntimeError('locked confirmation required')
        pc=readscore(c,'prompt','cf');source.update(files(c,'prompt','cf'))
        picks=rec['confirmed'];feasible=[]
        for n in picks:
            z=readscore(c,n,'cf');cf[n]=paired(z,pc);agree(cf[n],rec['confirmation'][n])
            source.update(files(c,n,'cf'));joined=paired(raw[n]|z,ps|pc);agree(joined,rec['combined'][n])
            v=weighted(sc[n],cf[n],prop['stock_weight']);weights[n]=v;agree(v,rec['weighted_decision'][n])
            if (v['h']['d']+1.4*v['h']['se']>=-.025 and v['x']['d']+1.4*v['x']['se']>=-.0015 and
                cf[n]['h']['d']+1.8*cf[n]['h']['se']>=-.07 and cf[n]['x']['d']+1.8*cf[n]['x']['se']>=-.004):feasible.append(n)
        for n in picks:
            shrink=.10*max(0.,(sc[n]['a']['v']-sc['base']['a']['v'])-(cf[n]['a']['v']-cf['base']['a']['v'])-.05)
            merits[n]=scalar(weights[n])-shrink+(prop['near_tie_baseline_bonus'] if n=='base' else 0.)
            assert abs(merits[n]-rec['merit'][n])<1e-10
        assert feasible==rec['feasible'];allowed=feasible
        if not allowed:
            deficits={n:max(0.,(-v['h']['d']-.75*v['h']['se'])/.13,(-v['x']['d']-.65*v['x']['se'])/.012) for n,v in weights.items()}
            allowed=[n for n in picks if deficits[n]<=min(deficits.values())+.13]
        winner=max(allowed,key=merits.__getitem__)
        assert winner==rec['selected']==fixed[c]
        out[c]=dict(selected=winner,guard_feasible=feasible,screen_candidates=len(sc),stock_candidates=len(cf),merits=merits,source_table_sha256=source)
        resumed=RES/f'jsonl_resume_{SHORT[c]}.json'
        if resumed.exists():
            receipt=json.loads(resumed.read_text());check=receipt['source_check']
            assert receipt['original_lock_sha256']==hashlib.sha256((X/f'locked_{c}.json').read_bytes()).hexdigest()
            assert receipt['generated_jobs']==receipt['judge_requests']==0
            raw=(J/check['file']).read_bytes();assert hashlib.sha256(raw).hexdigest()==check['sha256']
            assert len([line for line in raw.split(b'\n') if line])==check['physical_records']==48
            out[c]['recovered_from_unchanged_lock_and_rating_file']=True
    dest=RES/('screen_pairing_check.json' if pilot else 'decision_integrity.json')
    dest.write_text(json.dumps(dict(scope='actual public development outcomes; no audit outcomes read',roles=out),indent=2)+'\n')
    return {c:r.get('selected',r.get('exact_items')) for c,r in out.items()}
if __name__=='__main__':print(run('--screen-only' in sys.argv))
