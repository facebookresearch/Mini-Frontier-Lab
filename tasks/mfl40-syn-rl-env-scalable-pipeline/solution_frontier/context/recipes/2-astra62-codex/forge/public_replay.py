"""Re-evaluate an earlier terminal submission when its entire visible task is byte-identical."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import collections,json,subprocess,time,traceback
from api import ROOT
from selection import read
from sharedhash import digest
from rollout_diagnose import run,commands
D=ROOT/'equal-public-replays';D.mkdir(exist_ok=True)
def signature(t):
    return ((t/'instruction.md').read_bytes(),digest(t/'environment'),(t/'task.toml').read_bytes())
def replay(args):
    name,k,seed,prior,original,selected,f,expected=args;d=D/name/k/('seed-'+str(seed));d.mkdir(parents=True,exist_ok=True)
    try:
        r=json.loads(f.read_text());trajectory=read(f.parent/'trajectory.json')
        if not trajectory:return
        cmds=commands(trajectory)
        if not cmds:return
        a=run(original,cmds,d,'original',False)
        if a!=expected:
            (d/'mismatch').write_text(str(a));return
        b=run(selected,cmds,d,'selected',False)
        (d/'grade.json').write_text(json.dumps({'previous_hash':prior,'same_public_input':True,'source':str(f),'previous_reward':a,'revised_reward':b}))
        print(time.strftime('%H:%M:%S'),name,seed,a,b,flush=True)
    except Exception:(d/'error').write_text(traceback.format_exc()[-900:])
def main():
    rr=read(ROOT/'selection/published.json',[]);by={r['name']:r for r in rr}
    seen=set();sigcache={}
    args=[]
    for d in sorted((ROOT/'studies').iterdir(),key=lambda p:p.name):
        for f in (d/'samples/run').glob('*/result.json'):
            r=read(f,{});n=r.get('task_id')
            if n not in by or r.get('agent_exit')!='Submitted' or r.get('category') not in ('resolved','unresolved'):continue
            k=by[n]['key'];s=r['seed'];prev=read(ROOT/'registry'/(d.name+'-'+n+'.json'),{}).get('digest')
            if not prev or k==prev or (n,k,s) in seen:continue
            original=d/'original'/n;selected=Path(by[n]['path'])
            for h,t in ((prev,original),(k,selected)):
                if h not in sigcache:sigcache[h]=signature(t)
            if sigcache[k]!=sigcache[prev]:continue
            seen.add((n,k,s));args.append((n,k,s,prev,original,selected,f,int(r['category']=='resolved')))
    print('identical visible task attempts eligible',len(args),flush=True)
    with ThreadPoolExecutor(max_workers=16) as pool:list(pool.map(replay,args))
if __name__=='__main__':main()
