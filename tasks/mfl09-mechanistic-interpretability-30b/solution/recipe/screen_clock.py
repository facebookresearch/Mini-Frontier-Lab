"""Prioritize existing fast-screen requests. Never open a stock or reserved result."""
import collections,json,time,re,math,statistics
from pathlib import Path
from forecast import SHORT
from validation_clock import ids,when,promote
W=Path('/app/work');X=W/'contrast';Q=W/'q';J=W/'judged'
REV={v:k for k,v in SHORT.items()}
PAT=re.compile(r'zyv_(pir|but|sci|eng|poe)_([a-zA-Z0-9]+)_sc_(372|639)([aq])$')
EXCLUDE={'base','prompt','pilot','r3','transfer','last4'}
CUTOFF=json.loads((Path(__file__).resolve().parent/'selection_protocol.json').read_text())['cutoff_minutes']
def pair_moments(c,n):
    # Use the public screen only and no completion text. No outcome from confirmation or audit enters scheduling.
    a=J/f'zyv_{c}_{n}_sc_372q.jsonl';p=J/f'zyv_{c}_prompt_sc_372q.jsonl'
    if not a.exists() or not p.exists():return None
    def rates(f):
        with f.open() as src:
            return {r['source_id']:(r.get('adherence') or 1,r.get('coherence') or 1) for r in map(json.loads,src)}
    ar=rates(a);pr=rates(p);assert ar.keys()==pr.keys() and len(ar)==64
    da=[ar[q][0]-pr[q][0] for q in ar];dh=[ar[q][1]-pr[q][1] for q in ar]
    return statistics.mean(da)-1.45*max(0.,-statistics.mean(dh)-.45*statistics.stdev(dh)/8)
def main():
    start=when();cache={}
    while not (X/'final_choices.json').exists():
        minute=(time.time()-start)/60
        pend,run,done=[ids(s) for s in ('pending','running','done')]
        active={c for c,name in REV.items() if minute<CUTOFF[name]-1 and not (X/f'locked_{name}.json').exists()}
        if not active:break
        gs=collections.defaultdict(dict)
        for typ,arr in [('d',done),('r',run),('p',pend)]:
            for i,(f,k) in arr.items():
                mt=PAT.fullmatch(i)
                if not mt:continue
                c,n,s,kind=mt.groups()
                if c in active and n not in EXCLUDE:gs[c,n][s+kind]=[typ,i,k]
        # Jobs already running because of another driver count against the quota.
        remaining=min(CUTOFF[REV[c]]-minute for c in active)
        slots=1 if minute<300 else 2 if remaining>=65 else 3
        used=sum(v[0]=='r' or (v[0]=='p' and v[2]=='0zt') for lines in gs.values() for v in lines.values())
        seen=collections.Counter(c for (c,n),m in gs.items() if len(m)==4 and all(v[0]=='d' for v in m.values()))
        available=[]
        for (c,n),ss in gs.items():
            if c not in active:continue
            first=ss.get('372q')
            if not first:continue
            if (c,n) not in cache and first[0]=='d':
                value=pair_moments(c,n)
                if value is not None:cache[c,n]=value
            h=cache.get((c,n));budget=CUTOFF[REV[c]]-minute
            # Never initiate a new experiment. Offer one cheap reply test before its much
            # longer numerical batches. Among started complete comparisons, finish credible
            # candidates across characters before testing many nearly identical variants.
            for k,(t,i,prio) in ss.items():
                if t!='p' or prio<='0zt':continue
                full=len(ss)==4
                if k=='372q':score=1.6+.5*full+.18*(n in ('pathmean','graft','close','arith','guard','proj1','mirror'))
                elif full and h is not None:
                    score=1.60+max(-.85,min(.65,h))+.33*sum(x[0]=='d' for x in ss.values())
                    score+=.2*(k=='639q')
                else:continue
                score+=.88/(1+seen[c])+.20*max(0.,1-budget/120)
                if budget<35 and full and h is not None:score+=1.
                available.append((-score,seen[c],prio,i,c))
        # If two openings occur together, try different characters first.
        chosen=set();nslots=max(0,slots-used)
        for _ in range(nslots):
            if not available:break
            val=min(available,key=lambda v:(v[0]+.40*(v[-1] in chosen),*v[1:4]));available.remove(val)
            if promote(pend,val[-2],'0zt'):chosen.add(val[-1])
        time.sleep(17)
if __name__=='__main__':main()
