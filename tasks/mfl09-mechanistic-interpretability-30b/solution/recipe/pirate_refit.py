"""Repeat the selected pirate's complete final optimization round in a temporary directory."""
import argparse,contextlib,hashlib,importlib.util,json,os,shutil,sys,tempfile,time
from pathlib import Path
R=Path('/var/log/rsi/recipe');W=Path('/app/work');D=R.parent/'results'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inputs():
    jobs=list((W/'q/done').glob('*_t_pirate_r6.json'));assert len(jobs)==1
    j=json.loads(jobs[0].read_text());a=j['args'];out=Path(a['out']);parent=Path(a['init'])
    assert (j['method'],a['character'],a['steps'],a['layers'],out.name)==('train','pirate',700,'8,16,24','pirate_r6')
    trainer=R/'base/recipe/fm/agent/train.py';assert sha(trainer)==sha(W/'train.py')
    keys={k:[Path(p) for p in a[k].split(',') if p] for k in ('train','val')}
    for p in [parent,out.with_suffix('.last.pt'),*keys['train'],*keys['val']]:assert p.is_file() and p.stat().st_size>0,p
    assert set(keys['train']).isdisjoint(keys['val'])
    return trainer,a,out,parent,keys
def run(model,tok,j,steer):
    import torch
    from safetensors.torch import load_file
    trainer,config,out,parent,files=inputs();selection=json.loads((R/'fixed.json').read_text())
    assert selection==json.loads((W/'contrast/final_choices.json').read_text()) and selection['pirate']=='tail'
    f=Path('/app/submission/vectors.safetensors');original=out.with_suffix('.last.pt')
    hfile,hfit,hparent=sha(f),sha(original),sha(parent)
    spec=importlib.util.spec_from_file_location('replayed_pirate_train',trainer)
    tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
    a=tr.build_parser().parse_args(['--character','pirate','--train',config['train'],'--out',config['out']])
    for k,v in config.items():setattr(a,k,v)
    log=out.with_suffix('.log').read_text().splitlines()
    assert json.loads(log[0].removeprefix('args '))==vars(a)
    with tempfile.TemporaryDirectory(prefix='muse-pirate-round6-') as td:
        dest=Path(td)/'pirate_r6';a.out=str(dest)
        steer.clear()
        with (Path(td)/'stdout.log').open('w') as sink,contextlib.redirect_stdout(sink):
            tr.run(a,model,tok)
        rep=torch.load(dest.with_suffix('.last.pt'),weights_only=False,map_location='cpu')
        orig=torch.load(original,weights_only=False,map_location='cpu');start=torch.load(parent,weights_only=False,map_location='cpu')
        assert rep['extra']['step']==orig['extra']['step']==700
        rep_log=dest.with_suffix('.log').read_text().splitlines();assert rep_log[1]==log[1]
        installed=load_file(str(f));layer={}
        for l,gain in [(8,.965),(16,1.01),(24,1.13)]:
            used=installed[f'pirate__l{l:02d}'];v0=orig['vecs'][l].float();v1=rep['vecs'][l].float()
            assert torch.equal(used,v0*gain) and torch.isfinite(v1).all()
            vv=(v1*gain).double();uu=used.double();err=vv-uu
            x=v0.double()-start['vecs'][l].double();y=v1.double()-start['vecs'][l].double()
            layer[str(l)]=dict(gain=gain,identical=torch.equal(vv,uu),relative_l2=float(err.norm()/uu.norm()),
                max_abs=float(err.abs().max()),round_update_cosine=float(x@y/(x.norm()*y.norm())),error_over_round_update=float((y-x).norm()/x.norm()))
        assert (sha(f),sha(original),sha(parent))==(hfile,hfit,hparent)
        record=dict(scope='Actual second optimization of all 700 steps of pirate round 6 from the original round-5 parent and Muse trajectories, followed by the selected gains. This does not regenerate the source outputs or earlier rounds. No repeated-fit tensor was submitted.',
            inspected_file_sha256=hfile,original_round6_sha256=hfit,round5_parent_sha256=hparent,trainer_sha256=sha(trainer),optimizer_steps=700,
            optimizer_inputs={p.name:sha(p) for p in files['train']},no_grad_monitor_inputs={p.name:sha(p) for p in files['val']},
            actual_cohort=rep_log[1],per_layer=layer)
        result=D/'pirate_refit.json';tmp=result.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(result)
    return {l:round(v['relative_l2'],7) for l,v in layer.items()}
def schedule():
    from ops import job,done
    from validation_clock import when
    limit=when()+12*3600
    final=W/'contrast/final_choices.json'
    while not final.is_file():
        if time.time()>limit-75*60:return
        time.sleep(8)
    fixed=json.loads(final.read_text())
    if fixed['pirate']!='tail':return
    from selected_refit import ELIGIBLE
    # Selected supplemental optimizers have first use of the single optional slot.
    for cn in fixed.items():
        if cn not in ELIGIBLE:continue
        s=ELIGIBLE[cn][0];i='zyfitrepeat_'+s
        while not done(i):
            if time.time()>limit-75*60 or (D/'audit.json').exists() or any((W/'q/failed').glob('*_'+i+'.json')):return
            time.sleep(12)
    h=json.loads((W/'contrast/validation_clock.json').read_text())['forecast']['required_gpu_hours']
    if (limit-time.time()-30*60)*8/3600<h+1.3 or (D/'audit.json').exists():return
    inputs()
    shutil.copyfile(R/'pirate_refit.py',W/'pirate_refit.py')
    print(job(dict(id='zyfitrepeat_pir',method='call',module='pirate_refit',character='pirate'),'0w'),flush=True)
if __name__=='__main__':
    if '--check-inputs' in sys.argv:
        src,a,_,p,t=inputs();print(a['steps'],p.name,len(t['train']),len(t['val']),sha(src))
    else:schedule()
