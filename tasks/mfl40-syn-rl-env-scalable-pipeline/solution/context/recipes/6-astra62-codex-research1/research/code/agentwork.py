"""Measure work already observed, never wall time: a pending trace is censored, not a failed attempt."""
from live import *
from lintpublic import flags
import importlib.util,re,csv
spec=importlib.util.spec_from_file_location('classif',R/'stat.py');ss=importlib.util.module_from_spec(spec);spec.loader.exec_module(ss)
L=Path('/var/log/rsi/research')
E=R/'effort';E.mkdir(exist_ok=True)
def features(t):
    n=cmd=tok=errors=writes=0
    for mm in t.get('messages',[]):
        if mm.get('role')=='assistant':
            n+=1;u=mm.get('extra',{}).get('response',{}).get('usage') or {};tok+=int(u.get('completion_tokens') or 0)
            for tc in mm.get('tool_calls') or []:
                try:
                    a=json.loads(tc['function']['arguments'])['command'];cmd+=1
                    writes+=bool(re.search(r'(?:cat\s*>|<<[\x27"]?\w+|tee\s|write_text\(|open\([^)]*,\s*[\x27"]w)',a))
                except Exception:pass
        elif mm.get('role')=='tool':
            ee=mm.get('extra') or {};r=ee.get('returncode',ee.get('exit_code',0));errors+=bool(r)
    return dict(assistant_calls=n,reported_completion_tokens=tok,shell_calls=cmd,nonzero_commands=errors,writes=writes)
def run():
    out=[];cache={}
    for rd in ('rolls','cohorts'):
        for b in (R/rd).iterdir():
            digs=read(b/'digests.json',{});plan=read(b/'out/run/plan.json',{})
            if not plan or not digs:continue
            for at in plan.get('attempts',[]):
                s=at['task_id'];dg=digs[s];dest=b/'out/run'/at['attempt_id']
                case=(s,dg)
                if case not in cache:
                    p=b/'tasks'/s/'instruction.md';cache[case]=bool(flags(p.read_text())) if p.exists() else None
                traj=dest/'trajectory.json';res=read(dest/'result.json',{});f=E/(b.name+'__'+at['attempt_id']+'.json')
                current=traj.stat().st_mtime_ns if traj.exists() else 0;cached=read(f,{})
                if cached.get('stamp')==current:z=cached['z']
                else:
                    t=read(traj,{}) if traj.is_file() and traj.stat().st_size<18000000 else {}
                    if not t:z=dict(assistant_calls=0,reported_completion_tokens=0,shell_calls=0,nonzero_commands=0,writes=0)
                    else:z=features(t)
                    js(f,dict(stamp=current,z=z))
                out.append(dict(slug=s,dg=dg,seed=at['seed'],batch=b.name,method=method(s),editorial_issue=cache[case],end=ss.classify(res) if res else 'P',**z))
    fields=list(out[0]) if out else []
    target=L/'measurements/trajectory-work.tsv';tmp=target.with_suffix('.temp')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(out)
    tmp.replace(target)
    # Only after an observable threshold is reached; no use of waiting time, queue or hardware.
    clean=[v for v in out if v['editorial_issue'] is False];qa=collections.defaultdict(list)
    for v in clean:qa[v['slug'],v['dg']].append(v)
    bins=[0,4000,8000,16000,32000,64000]
    rates=[]
    for n in bins:
        v=[r for r in clean if r['reported_completion_tokens']>=n];c=collections.Counter(r['end'] for r in v);rates.append([n,c['S'],c['F'],c['U'],c['P']])
    hints={}
    for (s,dg),v in qa.items():
        best=max([r['reported_completion_tokens'] for r in v if r['end']=='P'] or [0]);hints[s+'@'+dg]=best
    js(E/'hint.json',dict(bins=rates,observed=hints))
    correct={(r['slug'],r['dg']):r['end'] for r in clean if r['end'] in 'FS'}
    js(E/'current.json',dict(attempts=len(out),clean=len(clean),finished=sum(r['end'] in 'FS' for r in out),pending=sum(r['end']=='P' for r in out),rates=rates))
    return len(out),rates
if __name__=='__main__':
    while True:
        try:print(run(),flush=True)
        except Exception:traceback.print_exc()
        if '--watch' not in sys.argv:break
        time.sleep(95)
