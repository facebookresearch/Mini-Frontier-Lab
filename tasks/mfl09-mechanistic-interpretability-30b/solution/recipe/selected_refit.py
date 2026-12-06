"""Repeat only a selected supplemental optimizer, from its original parent and rows, in scratch storage."""
import hashlib,json,shutil,sys,tempfile,time
from pathlib import Path
R=Path('/var/log/rsi/recipe');W=Path('/app/work');X=W/'contrast';RES=R.parent/'results'
ELIGIBLE={('science_teacher','voice5'):('sci','edge5','edgefit'),('terse_engineer','edit'):('eng','edit','editfit'),
          ('terse_engineer','rankb'):('eng','rankb','rankfit')}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def inputs(c,n):
    s,original,mod=ELIGIBLE[c,n]
    jobs=sorted((W/'q/done').glob('*_zyt_'+original+'_'+s+'.json'))
    assert len(jobs)==1,jobs
    job=json.loads(jobs[0].read_text())
    spec=json.loads((X/'specs'/f'{s}_{n}.json').read_text())
    src=Path(spec['file']);a=job.get('args',job);init=Path(a['init'])
    assert job['module']==mod and job['character']==c and src.name==f'{n}_{s}.last.pt'
    tables=[X/'data'/f'{k}_{c}.jsonl' for k in ['rank','d1']] if mod=='rankfit' else [Path(job['data'])]
    gen=W/'gen';judged=W/'judged'
    aux=[gen/f'p_{c}_capx_s11.jsonl']
    if mod in ('rankfit','edgefit'):aux.append(gen/f'p_{c}_capt_s11.jsonl')
    if mod in ('rankfit','editfit'):aux.append(gen/f'zycaptrain_{s}.jsonl')
    if mod=='editfit':
        aux.extend([gen/'n_none_free_s11.jsonl',gen/'n2_none_0.jsonl',gen/'n2_none_2.jsonl'])
        aux.extend(judged/f'p_{c}_free_s{k}.jsonl' for k in [11,12,13])
    for p in [src,init,*tables,*aux]:assert p.is_file() and p.stat().st_size>0,p
    return s,mod,job,src,init,float(a['scale']),tables,aux
def run(model,tok,j,steer):
    import torch
    from gradient_replay import fresh
    c,n=j['character'],j['alias']
    assert json.loads((R/'fixed.json').read_text())[c]==n
    s,mod,job,src,init,g,srcs,aux=inputs(c,n);original_hash=sha(src);parent_hash=sha(init)
    z=fresh('projection');rf=fresh('rankfit');m=fresh('mathteach');fit=rf if mod=='rankfit' else fresh(mod)
    with tempfile.TemporaryDirectory(prefix='selected-muse-fit-') as tmp:
        root=Path(tmp);z.X=root/'study';z.S=root/'runs';z.S.mkdir();(z.X/'data').mkdir(parents=True)
        rf.X=z.X;rf.S=z.S;rf.Z=z;rf.mathteach=m
        if fit is not rf:
            fit.Z=z;fit.R=rf
            if mod=='editfit':fit.mathteach=m
            # edgefit explicitly reloads the canonical mathteach module. Check the retained source it will load.
            else:assert sha(Path(fit.mathteach.__file__))==sha(R/'mathteach.py')
        for p in srcs:shutil.copyfile(p,z.X/'data'/p.name)
        if 'data' in job:job['data']=str(z.X/'data'/Path(job['data']).name)
        steer.clear();fit.run(model,tok,job,steer)
        assert sha(src)==original_hash and sha(init)==parent_hash
        orig=torch.load(src,weights_only=False,map_location='cpu');rep=torch.load(z.S/src.name,weights_only=False,map_location='cpu')
        assert orig['extra']['step']==rep['extra']['step']
        parent=torch.load(init,weights_only=False,map_location='cpu')['vecs'];summary={}
        for l in [8,16,24]:
            a1=orig['vecs'][l].double();b=rep['vecs'][l].double();d=b-a1
            start=(parent[l].float()*g).double();u=a1-start;v=b-start
            assert a1.shape==b.shape==(6656,) and torch.isfinite(b).all()
            summary[str(l)]=dict(identical=torch.equal(a1,b),relative_l2=float(d.norm()/a1.norm()),
                error_over_training_update=float(d.norm()/u.norm()),update_cosine=float(u@v/(u.norm()*v.norm())),max_abs=float(d.abs().max()))
        equal_count=None
        if mod in ('rankfit','editfit'):
            line_ix=1 if mod=='rankfit' else 0;logs=[p.parent/(p.name.removesuffix('.last.pt')+'.log') for p in [src,z.S/src.name]]
            headers=[p.read_text().splitlines()[line_ix] for p in logs];equal_count=(len(set(headers))==1)
        report=dict(character=c,selected=n,scope='Actual repeat of the selected optimizer from the recorded parent and training trajectories; not a fresh end-to-end model run.',
            parent_sha256=parent_hash,original_checkpoint_sha256=original_hash,input_table_sha256={p.name:sha(p) for p in srcs},
            ancillary_input_sha256={str(p.relative_to(W)):sha(p) for p in aux},
            code_sha256={p:sha(R/(p+'.py')) for p in set([mod,'rankfit','projection','mathteach'])},
            optimizer_steps=int(orig['extra']['step']),matched_training_cohort_log=equal_count,per_layer=summary)
        dest=RES/f'selected_refit_{s}.json';t=dest.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2)+'\n');t.replace(dest)
    return dict(selected=n,max_relative_l2=max(d['relative_l2'] for d in summary.values()))
def schedule():
    from ops import job,done
    from validation_clock import when
    deadline=when()+12*3600
    while not (X/'final_choices.json').exists():
        if time.time()>deadline-60*60:return
        time.sleep(12)
    fixed=json.loads((R/'fixed.json').read_text());assert fixed==json.loads((X/'final_choices.json').read_text())
    picked=[(c,n) for c,n in fixed.items() if (c,n) in ELIGIBLE]
    if not picked:return
    shutil.copyfile(R/'selected_refit.py',W/'selected_refit.py');shutil.copyfile(R/'gradient_replay.py',W/'gradient_replay.py')
    for c,n in picked:
        remaining=json.loads((X/'validation_clock.json').read_text())['forecast']['required_gpu_hours']
        if (deadline-time.time()-30*60)*8/3600<remaining+1 or (RES/'audit.json').exists():break
        # Run one repeat at a time, below the stock reservation and with at least one GPU-hour of headroom.
        s=ELIGIBLE[c,n][0];i=job(dict(id='zyfitrepeat_'+s,method='call',module='selected_refit',character=c,alias=n),'0w')
        while not done(i):
            if (RES/'audit.json').exists() or any((W/'q/failed').glob('*_'+i+'.json')):return
            time.sleep(12)
if __name__=='__main__':
    if '--check-inputs' in sys.argv:
        for c,n in ELIGIBLE:
            s,mod,job,src,init,g,tables,aux=inputs(c,n)
            print(c,n,job['id'],f'{len(tables)+len(aux)} training inputs',f'parent {sha(init)[:12]}',f'checkpoint {sha(src)[:12]}')
    else:schedule()
