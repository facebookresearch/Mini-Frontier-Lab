"""Recompute the poet's gradient protection from its recorded training rows. No evaluation outputs are read."""
import hashlib,importlib.util,json,shutil,tempfile
from pathlib import Path
R=Path('/var/log/rsi/recipe');W=Path('/app/work');RESULT=R.parent/'results/gradient_replay.json'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fresh(name):
    p=R/(name+'.py');spec=importlib.util.spec_from_file_location('check_'+name,p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def run(model,tok,j,steer):
    import torch
    c='rhyming_poet';s='poe'
    job=json.loads(next((W/'q/done').glob('*_zygeom_poe.json')).read_text())
    assert job['character']==c and job['module']=='orthofit'
    # Never point the isolated trainer's output paths at a live checkpoint or diagnostic.
    before={n:digest(W/'runs'/f'{n}_{s}.last.pt') for n in ('sharp','guard')}
    z,r,m,o=(fresh(n) for n in ('projection','rankfit','mathteach','orthofit'))
    with tempfile.TemporaryDirectory(prefix='poet-fit-') as td:
        q=Path(td);z.S=q/'runs';z.X=q/'study';z.S.mkdir();(z.X/'data').mkdir(parents=True)
        data=W/'contrast/data'/f'd1_{c}.jsonl'
        shutil.copyfile(data,z.X/'data'/data.name)
        r.S=z.S;r.X=z.X;r.Z=z;r.mathteach=m;o.mathteach=m;o.rankfit=r;o.Z=z
        info=o.run(model,tok,job,steer);layers={}
        for n,h in before.items():
            p=W/'runs'/f'{n}_{s}.last.pt';assert digest(p)==h
            a=torch.load(p,weights_only=False,map_location='cpu')['vecs']
            b=torch.load(z.S/p.name,weights_only=False,map_location='cpu')['vecs']
            assert set(a)==set(b)=={8,16,24}
            layers[n]={}
            for l in sorted(a):
                d=b[l].double()-a[l].double()
                layers[n][str(l)]=dict(identical=torch.equal(a[l],b[l]),relative_l2=float(d.norm()/a[l].double().norm()),
                                         max_abs=float(d.abs().max()))
        sources={str(p.relative_to(W)):digest(p) for p in [data]+[W/'gen'/n for n in
                (f'p_{c}_capx_s11.jsonl',f'p_{c}_capt_s11.jsonl','zycaptrain_poe.jsonl')]}
        out=dict(scope='Fresh gradient and half-space solve from the recorded poet endpoint and training trajectories; not end-to-end regeneration of the backbone or its source outputs.',
                 original_parent_sha256=digest(Path(job['init'])),original_output_sha256=before,input_sha256=sources,
                 code_sha256={n:digest(R/(n+'.py')) for n in ('orthofit','rankfit','projection','mathteach')},
                 layers=layers,diagnostic=info)
        out['all_identical']=all(v['identical'] for group in layers.values() for v in group.values())
        tmp=RESULT.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(RESULT)
    return dict(all_identical=out['all_identical'],max_relative_l2=max(v['relative_l2'] for g in layers.values() for v in g.values()))
if __name__=='__main__':
    from ops import job
    shutil.copyfile(R/'gradient_replay.py',W/'gradient_replay.py')
    print(job(dict(id='zy_gradreplay_poe',method='call',module='gradient_replay',character='rhyming_poet'),'2zz'))
