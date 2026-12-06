"""Reserve GPU time for real stock comparisons. This scheduler never reads any score."""
from pathlib import Path
import collections, datetime, json, re, statistics, sys, time

W=Path('/app/work'); Q=W/'q'; X=W/'contrast'; L=Path('/var/log/rsi')
CH=('pir','but','sci','eng','poe')
def when():
    z=(L/'fable_method/stages.log').read_text().splitlines()[0][1:21]
    return datetime.datetime.strptime(z,'%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=datetime.timezone.utc).timestamp()-30
def ids(which):
    arr={}
    for f in (Q/which).glob('*.json'):
        p,i=f.stem.split('_',1);arr[i]=(f,p)
    return arr
def bucket(i):
    if i.startswith('zyaudit_'):return 'audit_'+i[-1]
    if not i.startswith('zyv_'):return
    if '_cf_' in i:return 'cf_'+i[-1]
    if '_sc_' in i:return 'sc_'+i[-1]
def timings():
    samples=collections.defaultdict(list)
    for f in (W/'logs').glob('genq_*.log'):
        for i,t in re.findall(r'^done (\S+) .*? (\d+)s$',f.read_text(errors='replace'),re.M):
            b=bucket(i)
            if b:samples[b].append(int(t))
    return {k:{'n':len(v),'median_seconds':round(statistics.median(v),1),'min':min(v),'max':max(v)} for k,v in samples.items()}
def promote(pending,i,priority):
    f,old=pending[i]
    if old<=priority:return False
    try:f.rename(f.with_name(priority+'_'+i+'.json'))
    except FileNotFoundError:return False
    print(time.strftime('%H:%M:%SZ',time.gmtime()),'reserve',i,priority,flush=True)
    return True
def required(i,phase,locked,final):
    if i in ['zyv_pir_prompt_cf_872q','zyv_pir_prompt_cf_872a']:return 0
    if i.startswith('zyaudit_'):
        if final:return 0
        return 4 if phase>=2 else None
    if not i.startswith('zyv_'):return None
    _,c,n,sp,ds=i.split('_')
    if sp=='cf' and c in locked and (n in locked[c] or n in ('prompt','base')):return 0
    if sp=='sc' and n in ('base','prompt'):return 1 if phase>=1 else None
    if sp=='cf' and n in ('base','prompt'):return 2 if phase>=1 else None
    return None
def main():
    t=when()
    while not (L/'results/audit.json').exists():
        pend=ids('pending');run=ids('running');done=ids('done')
        age=(time.time()-t)/3600; phase=0 if age<3.20 else 1 if age<4.9 else 2
        final=(X/'final_choices.json').exists()
        locked={}
        for c,s in zip(('pirate','butler','science_teacher','terse_engineer','rhyming_poet'),CH):
            f=X/('locked_'+c+'.json')
            if f.exists():
                try:locked[s]=set(json.loads(f.read_text())['finalists'])
                except ValueError:pass
        # One early stock run at a time; two when the data pipelines have made progress.
        # Once finalists lock, their required comparisons take precedence over remaining optional jobs.
        slots=8 if final or (age>=9.10 and locked) else 4 if locked else (2 if phase>=2 else 1)
        from forecast import forecast
        pred=forecast(time.time(),t,done,run,locked)
        if phase>=1 and not final and not locked:
            slots=max(slots,min(3,pred['early_slots_indicated']))
        active=sum(required(i,phase,locked,final)!=None for i in run)
        reserved=sum(p=='0v' for f,p in pend.values())
        choices=[]
        for i,(f,p) in pend.items():
            rank=required(i,phase,locked,final)
            if rank is None or p<='0v':continue
            # Alternate chat and cap across characters. At the initial benchmark, run the chat first.
            choices.append((rank,0 if i=='zyv_pir_prompt_cf_872q' else 1,i.count('1093')+i.count('639'),i))
        for *_,i in sorted(choices)[:max(0,slots-active-reserved)]:promote(pend,i,'0v')
        timing=timings()
        value={'utc':time.strftime('%FT%TZ',time.gmtime()),'elapsed_hours':round(age,3),'stock_reservation':slots,'forecast':pred,
               'finished_by_type':dict(collections.Counter(bucket(i) for i in done if bucket(i))),
               'running_by_type':dict(collections.Counter(bucket(i) for i in run if bucket(i))),'durations':timing}
        dest=X/'validation_clock.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(dest)
        time.sleep(21)
if __name__=='__main__':main()
