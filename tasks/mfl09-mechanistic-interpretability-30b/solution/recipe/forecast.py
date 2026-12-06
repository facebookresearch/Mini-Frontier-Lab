"""Forecast required GPU time using job identifiers and elapsed times only; no answer or rating is opened."""
from pathlib import Path
import statistics,math,re,collections
SHORT=dict(pirate='pir',butler='but',science_teacher='sci',terse_engineer='eng',rhyming_poet='poe')
def cls(i):
    if i.startswith('zyaudit_'):return 'audit_'+i[-1]
    if not i.startswith('zyv_'):return None
    if '_sc_' in i:return 'sc_'+i[-1]
    if '_cf_' in i:
        if i.startswith('zyv_pir_') and '_872' in i:return 'raw_'+i[-1]
        return 'cf_'+i[-1]
    return None
DEFAULT=dict(sc_q=100,sc_a=395,raw_q=495,raw_a=1260,cf_q=370,cf_a=770,audit_q=790,audit_a=690)
def estimates():
    ss=collections.defaultdict(list)
    for f in Path('/app/work/logs').glob('genq_*.log'):
        for i,t in re.findall(r'^done (\S+) .*? (\d+)s$',f.read_text(errors='replace'),re.M):
            k=cls(i)
            if k:ss[k].append(int(t))
    out={}
    for k,val in DEFAULT.items():
        r=sorted(ss[k]);a=min(1.,len(r)/4)
        v=r[min(len(r)-1,math.floor(.65*len(r)))] if r else val
        out[k]=dict(n=len(r),seconds=round(val*(1-a)+v*a,1))
    return out
def forecast(now,start,done,run,locked):
    est=estimates();want=set();pending=collections.Counter()
    for c in SHORT.values():
        for n in ['base','prompt']:
            for seed in [372,639]:
                for k in 'qa':want.add(f'zyv_{c}_{n}_sc_{seed}{k}')
        final=list(locked[c]) if c in locked else ['base','unlocked1','unlocked2']
        for n in set(final+['prompt','base']):
            for seed in [872,1093]:
                for k in 'qa':want.add(f'zyv_{c}_{n}_cf_{seed}{k}')
        for n in ['base','prompt','file']:
            for ix in range(2):
                for k in 'qa':want.add(f'zyaudit_{c}_{n}_{ix}{k}')
    for i in want:
        if i not in done:pending[cls(i)]+= .55 if i in run else 1.
    hours=sum(est[k]['seconds']*v for k,v in pending.items())/3600.
    lock=start+9*3600+6*60
    deadline=start+12*3600
    # Reserve 28 minutes after generation for batched judging, publication and review. Leave 7% runtime slack.
    remaining=(deadline-max(now,lock)-28*60)*8/3600.
    early=(lock-now)/3600.
    suggested=math.ceil((1.07*hours-remaining)/max(.18,early)) if early>0 else 8
    return dict(required_gpu_hours=round(hours,2),unlocked_assumption='two non-baseline finalists per character',
                post_lock_gpu_hours=round(remaining,2),early_slots_indicated=max(0,min(8,suggested)),
                estimates=est,not_yet_done=dict(pending))
