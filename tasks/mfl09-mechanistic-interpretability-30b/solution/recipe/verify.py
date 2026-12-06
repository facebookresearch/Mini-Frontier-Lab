"""Verify the installed tensor bytes against the selected checkpoints and the data split against recorded jobs."""
from ops import *
import subprocess,math,collections
RES=Path('/var/log/rsi/results')
def verify(choices,path=Path('/app/submission/vectors.safetensors'),write_manifest=True):
    import torch
    from safetensors import safe_open
    with safe_open(str(path),framework='pt',device='cpu') as sf:
        assert sf.metadata() is None
        names=set(sf.keys());want=set();rows={}
        for c,n in choices.items():
            spec=json.loads((X/'specs'/f'{SHORT[c]}_{n}.json').read_text())
            origin=Path(spec['file']);cp=torch.load(origin,weights_only=False,map_location='cpu')
            norms={};ratios={}
            for l,v in cp['vecs'].items():
                k=f'{c}__l{int(l):02d}';want.add(k);u=sf.get_tensor(k)
                ref=v.detach().float().cpu()*spec['scale']
                assert u.shape==(6656,) and u.dtype==torch.float32 and torch.isfinite(u).all() and torch.equal(u,ref),(c,k)
                norms[str(l)]=float(u.norm())
                if l in cp.get('mean_norm',{}):ratios[str(l)]=float(u.norm())/float(cp['mean_norm'][l])
            planned=cp.get('args',{}).get('steps');observed=cp.get('extra',{}).get('step')
            if isinstance(planned,int) and isinstance(observed,int):assert planned==observed,(c,'incomplete checkpoint',planned,observed)
            rows[c]={'choice':n,'scale_already_applied':spec['scale'],'parent_checkpoint':origin.name,
                     'parent_sha256':hashlib.sha256(origin.read_bytes()).hexdigest(),'norms':norms,'norm_over_mean_residual':ratios,
                     'last_step':observed,'planned_steps':planned if isinstance(planned,int) else None}
        assert set(choices)==set(C) and names==want
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    proc=subprocess.run(['/opt/grader/bin/python','/opt/rsi/check_submission.py'],text=True,capture_output=True,check=True)
    data={'sha256':sha,'size':path.stat().st_size,'tensors':len(want),'source_equal':True,'characters':rows,'format_check':proc.stdout.strip()}
    if write_manifest:
        RES.mkdir(exist_ok=True);(RES/'lineage.json').write_text(json.dumps(data,indent=2)+'\n')
    return data
def provenance():
    held={r['prompt'] for s in ['sweep','collect'] for r in read(P/f'dev_{s}.jsonl')}
    ar={r['prompt'] for s in ['caps','capc','audit_cap'] if (D/f'{s}.jsonl').is_file() for r in read(D/f'{s}.jsonl')}
    files=set()
    for p in (Q/'done').glob('*.json'):
        j=json.loads(p.read_text());a=j.get('args') or {}
        if j['method']=='train':
            files.update(Path(f) for f in (a.get('train') or '').split(',') if f)
        if j['method']=='call' and j.get('module') in ['projection','mirrorcache','bridgefit','editfit','endfit','edgefit']:
            if isinstance(j.get('data'),str):files.add(Path(j['data']))
        if a.get('tree'):files.add(Path(a['tree']))
    for pattern in ['rank_*.jsonl','calcteach.jsonl','closure_*.jsonl','repair_items.jsonl','errpair_*.jsonl']:
        files.update(D.glob(pattern))
    missing=[];compared=0;overlap=[];kinds=collections.Counter()
    for f in sorted(files):
        if not f.exists():missing.append(str(f));continue
        with f.open() as z:
            for l in z:
                r=json.loads(l);p=r.get('prompt')
                if isinstance(p,str):
                    compared+=1
                    if p in held or p in ar:overlap.append(str(f))
                    kinds['public training questions' if r.get('source_id','') and str(r['source_id']).startswith('se:') else 'other or provenance on parent data']+=1
    assert not overlap and not missing,(set(overlap),missing)
    d=dict(training_files=len(files),training_rows_checked=compared,distinct_heldout_human_questions=len(held),
           distinct_heldout_arithmetic_items=len(ar),exact_prompt_overlaps=len(overlap))
    from sourcecheck import scan
    d['source_audit']=scan(files)
    from judge_provenance import run as verify_judge_sources
    d['judge_input_audit']=verify_judge_sources()
    (RES/'training_split_check.json').write_text(json.dumps(d,indent=2)+'\n');return d
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='provenance':print(provenance())
    else:print(verify(json.loads((ROOT/'fixed.json').read_text()))['format_check'])
