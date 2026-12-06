"""Stratified true-agent sampling. All calls use the official unmodified sample.sh and isolated hash snapshots."""
from live import *
from cohort import cohort
import concurrent.futures as F
def catalog():
    active=0;tried=set();byfam=collections.Counter();snap={}
    for root in ('rolls','cohorts'):
        for b in (R/root).iterdir():
            hashes=read(b/'digests.json',{});plan=read(b/'out/run/plan.json')
            if not hashes:continue
            if plan:
                ats=[(z.get('task_id'),z.get('seed',1),z['attempt_id']) for z in plan.get('attempts',[])]
            else:
                k=4 if 'four' in b.name or 'pilot-seven' in b.name else 1
                ats=[(s,n,s+'--seed-'+str(n)) for s in hashes for n in range(1,k+1)]
            for s,seed,ai in ats:
                tried.add((s,hashes.get(s),seed));byfam[method(s)]+=1
                if not (b/'out/run'/ai/'result.json').exists():active+=1
    return active,tried,byfam
G=['flowxml','levels','pareto','sed','printps','irsql','xslt','opt','irjq','trigger','synth','sql','inverse','perf','jq']
def main():
    ex=F.ThreadPoolExecutor(18);last=0
    while not (R/'ctl'/'stop-strata').exists():
        try:
            active,tried,cf=catalog();lim=ctl('strata-total',153);free=lim-active
            if free<2:time.sleep(8);continue
            tier={}
            for root,meta in [('admitted','adm'),('finalpool','ready-admit'),('derivepool','derive-admit'),('sealpool','seal-admit'),('uppool','up-admit')]:
                if not (R/root).is_dir():continue
                for p in (R/root).iterdir():
                    if (R/'veto'/p.name).exists():continue
                    rec=read(R/meta/(p.name+'.json'),{});reject=read(R/'sealmeta'/(p.name+'.json'),{})
                    if rec.get('ok') and (reject.get('ok') is not False or root in ('derivepool','uppool')):tier[p.name]=(root,rec['dg'],method(p.name))
            pool=collections.defaultdict(list)
            hasout=collections.defaultdict(set)
            for r in (R/'outcomes').glob('*.json'):
                v=read(r,{})
                if v.get('slug'):hasout[(v['slug'],v['dg'])].add(v.get('category'))
            rng=random.Random(int(time.time()//130))
            for s,(b,dg,m) in tier.items():
                if (s,dg,1) in tried:continue
                earlier=any(k[0]==s for k in tried)
                if b=='admitted' and (m not in ('proofscale','indexlog','make','sed','printps','levels','pareto','flowxml','irsql','xslt') or earlier):continue
                weight=({'admitted':0,'finalpool':1.1,'derivepool':1.45,'sealpool':1.5,'uppool':1.8}[b]) + (1.4 if not earlier else 0)
                if m in ('proofscale','indexlog','make','sed','printps','levels','pareto','make') and cf[m]<9:weight+=4.8
                weight+=({'flowxml':2.4,'xslt':2.3,'irsql':1.8,'levels':2,'pareto':2,'sed':2.1,'printps':2,'proofscale':2.4,'indexlog':2.5,'make':2}.get(m,-.4)) + rng.random()
                pool[m].append((weight,s,b,dg))
            for m in pool:pool[m].sort(reverse=True)
            rows=[]
            while len(rows)<min(14,free) and any(pool.values()):
                best=max((arr[0][0]-.48*sum(v[0]==m for v in rows),m) for m,arr in pool.items() if arr)[1]
                _,s,b,dg=pool[best].pop(0);rows.append((best,s,b,dg))
            if not rows:time.sleep(12);continue
            lab='strata-'+str(time.time_ns());src=R/'stratastage'/lab;src.mkdir(parents=True)
            for m,s,b,dg in rows:shutil.copytree(R/b/s,src/s)
            ex.submit(cohort,[x[1] for x in rows],1,lab,src);print('STRATA',active,'start',collections.Counter(x[0] for x in rows),flush=True);time.sleep(6)
        except Exception:traceback.print_exc();time.sleep(6)
if __name__=='__main__':main()
