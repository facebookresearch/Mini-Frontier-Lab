"""Averaging at fixed training steps and a cross-lineage comparison for the two persona-first fits."""
from rounds import *
from intact import nominate
from evaluate import compare,readscore,idof
import io,math
import torch

def kept_steps(a):
    end=int(a['steps']);period=int(a['eval_every'])
    return sorted({n for n in range(period,end+1,period) if n>=.40*end}|{end})
def folder(c):return X/'trajectory'/target(c,'base')[0].stem.split('.')[0]
def observe_one(c):
    src,j,_=target(c,'base');out=folder(c);out.mkdir(exist_ok=True,parents=True)
    prev=None
    while True:
        if src.exists():
            st=src.stat();sig=(st.st_mtime_ns,st.st_size)
            if sig!=prev:
                try:
                    # The trainer writes in place. Never archive a partial serialization.
                    data=src.read_bytes();d=torch.load(io.BytesIO(data),map_location='cpu',weights_only=False)
                except (OSError,RuntimeError,EOFError):time.sleep(.5);continue
                n=int(d['extra']['step']);keys=kept_steps(d['args'])
                if n in keys:
                    assert all(v.dtype==torch.float32 and v.numel()==6656 for v in d['vecs'].values())
                    save=out/f'{n:04d}.pt'
                    if not save.exists():
                        tmp=save.with_suffix('.part');tmp.write_bytes(data);os.replace(tmp,save)
                        note('fixed-step snapshot',c,n)
                prev=sig
                if all((out/f'{k:04d}.pt').exists() for k in keys):return
                if done(j):raise RuntimeError(f'missing fixed-step snapshots: {c} {keys} {n}')
        time.sleep(4)
def observe():
    if os.environ.get('RSI_ROUND5_FALLBACK')=='1':return
    ch=C
    if os.environ.get('RSI_FIXED')=='1':
        import fusion
        leaf=fusion.leaves(json.loads((ROOT/'fixed.json').read_text()))
        ch=[c for c in C if leaf[c]&{'pathmean','graft'}]
    if ch:
        with ThreadPoolExecutor(len(ch)) as ex:list(ex.map(observe_one,ch))
def unit(v):return v/v.norm().clamp_min(1e-12)
def form(c,n):
    src,j,g=target(c,'base');waitfor(lambda:done(j));d=torch.load(src,map_location='cpu',weights_only=False)
    times=kept_steps(d['args']);paths=[folder(c)/f'{t:04d}.pt' for t in times]
    waitfor(lambda:all(f.is_file() for f in paths));ss=[torch.load(f,map_location='cpu',weights_only=False) for f in paths]
    assert len(ss)>=3 and [s['extra']['step'] for s in ss]==times and all(torch.equal(d['vecs'][l],ss[-1]['vecs'][l]) for l in [8,16,24])
    w={};stats={};other=None
    if n=='graft':
        assert c in ['butler','science_teacher']
        waitfor(lambda:done('t_'+c+'_r6'))
        other=torch.load(S/(c+'_r6.last.pt'),map_location='cpu',weights_only=False)['vecs']
    for l,p in zip([8,16,24],[.93,.78,.45]):
        end=d['vecs'][l].double()*g
        v=torch.stack([unit(s['vecs'][l].double()) for s in ss]);m=len(v)//2
        left=unit(v[m]-v[0]);right=unit(v[-1]-v[m]);agree=max(0.,float(left@right))
        # Average noisy directions at equal fixed steps. Return only the part of the
        # endpoint drift supported by *both* halves of the trajectory.
        avg=v.mean(0);axis=unit(left+right);trend=((v[-1]-avg)@axis)*axis
        u=unit(avg+agree*trend)*end.norm()
        diag=dict(agreement=agree,retained_gain=g,path_change_over_endpoint=float((u-end).norm()/end.norm()))
        if other is not None:
            v2=.925*other[l].double();nrm=(u.norm()**p)*(v2.norm()**(1-p))
            diag.update(persona_share=p,parent_cosine=float(unit(u)@unit(v2)))
            u=unit(p*unit(u)+(1-p)*unit(v2))*nrm
        diag['change_over_endpoint']=float((u-end).norm()/end.norm())
        stats[l]=diag;w[l]=u.float()
    out=S/(n+'_'+SHORT[c]+'.last.pt');tmp=out.with_suffix('.part')
    torch.save(dict(vecs=w,mean_norm=d['mean_norm'],args=dict(method=n,source=str(src),steps=times,diagnostics=stats),extra=dict(step=times[-1])),tmp)
    os.replace(tmp,out);save_spec(c,n,out);note('formed',c,n,times,stats)
    return stats
def trial(c,n):
    diag=form(c,n);s=load_spec(c,n)
    if os.environ.get('RSI_FIXED')=='1':return
    ids=queue(c,n,s['file'],seed=372,items=False,priority='2r');finish(ids)
    waitfor((J/(idof(c,'base','sc',372)+'.jsonl')).exists)
    one=lambda name:{k:v for k,v in readscore(c,name,'sc').items() if k[1]==372}
    d=compare(one(n),one('base'));a,h=d['a'],d['h']
    yes=(a['d']+.60*a['se']>.035 and h['d']+.65*h['se']>=-.065 or
         h['d']+.35*h['se']>.105 and a['d']+.60*a['se']>=-.055)
    result=dict(method=n,character=c,advance_to_full=bool(yes),layer_changes=diag,paired_screen=d)
    f=X/f'{n}_{SHORT[c]}_trial.json';f.write_text(json.dumps(result,indent=2)+'\n')
    shutil.copyfile(f,Path('/var/log/rsi/results')/f.name)
    if yes:
        nominate(c,n);finish(queue(c,n,s['file'],priority='4c'))
    note('fixed-step screen',c,n,round(a['d'],4),round(h['d'],4),yes)
def main():
    with ThreadPoolExecutor(8) as ex:
        fs=[ex.submit(observe)]+[ex.submit(trial,c,'pathmean') for c in C]
        fs.extend(ex.submit(trial,c,'graft') for c in ['science_teacher','butler'])
        for f in fs:f.result()
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='observe':observe()
    else:main()
