"""Check training-only CPU preprocessing under the fixed replay and a fresh Python hash seed."""
import hashlib,json,os,random,re,subprocess,sys
from pathlib import Path
from selected_refit import ELIGIBLE,inputs
R=Path(__file__).resolve().parent

def digest(rows):
    # Frame records separately. Preserve integer target IDs, tensor dtypes/shapes/values,
    # and sampling order. No question, reply, or tensor content is written to the report.
    import torch
    def default(v):
        if not isinstance(v,torch.Tensor):raise TypeError(type(v))
        z=v.detach().cpu().contiguous()
        return {'dtype':str(z.dtype),'shape':list(z.shape),'bytes':hashlib.sha256(z.numpy().tobytes()).hexdigest()}
    h=hashlib.sha256()
    for row in rows:
        b=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False,default=default).encode()
        h.update(len(b).to_bytes(8,'big'));h.update(b)
    return {'rows':len(rows),'sha256':h.hexdigest()}

def one(c,n,tok):
    from gradient_replay import fresh
    s,mod,job,src,init,g,tables,aux=inputs(c,n);z=fresh(mod)
    if mod=='rankfit':
        a=job['args'];rng=random.Random(a.get('seed',3671))
        e,p,h,x,y=z.prep(tok,c,rng,a.get('maxpairs',1000),a.get('arith_n',1800),a.get('rank',True))
        groups=dict(sequences=e,pairs=p,chat_anchors=h,exact_anchors=x,numeric_choices=y)
        header=src.with_name(src.name.removesuffix('.last.pt')+'.log').read_text().splitlines()[1]
        assert header==f'pairs {len(p)} seqs {len(e)} chat anchors {len(h)} cap {len(x)} arithmetic decisions {len(y)}'
    elif mod=='editfit':
        e,p,cl,co,targets,ci,num,anchor=z.data(tok,job,random.Random(20141))
        groups=dict(sequences=e,local_pairs=p,copied_rows=cl,original_rows=co,aligned_positions=targets,
                    exact_anchors=ci,numeric_choices=num,chat_anchors=anchor)
        header=src.with_name(src.name.removesuffix('.last.pt')+'.log').read_text().splitlines()[0]
        assert re.fullmatch(fr'local edits {len(p)} copied-content rows {len(cl)} aligned neutral targets \d+',header)
    else:
        eq=z.pairs(tok,z.R.reads(job['data']));nn=z.numbers(tok,c)
        groups={f'{a}_{split}':v for a,halves in eq.items() for split,v in zip(['fit','held'],halves)}
        groups.update(numeric_fit=nn[0],numeric_held=nn[1])
        geo=json.loads((R.parent/'results'/f'edge5_{s}_calibration.json').read_text())
        for a in ['style','quality']:assert min(74,len(eq[a][0]))==geo['gradient_examples'][a]
    return {k:digest(v) for k,v in groups.items()}

def main():
    if '--one' in sys.argv:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained('/model-cache/muse',local_files_only=True)
        out={c+':'+n:one(c,n,tok) for c,n in ELIGIBLE}
        print(json.dumps(out,sort_keys=True));return
    work={}
    for label,seed in [('fixed_replay','0'),('fresh_process','random')]:
        env=dict(os.environ,PYTHONHASHSEED=seed,CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1')
        p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--one'],capture_output=True,text=True,env=env)
        if p.returncode:raise RuntimeError(p.stderr[-1600:])
        work[label]=json.loads(p.stdout.strip().splitlines()[-1])
    assert work['fixed_replay']==work['fresh_process'],'Training preprocessing differs across Python hash seeds'
    out=dict(scope='Actual tokenizer and training sampler on the recorded trajectories. Checked sampled positions, weights, pairing, ordering and arithmetic choices; no neural fit or evaluation in this check.',
        process_hash_seeds=['0','random'],matches_across_processes=True,original_logged_sizes_checked=True,groups=work['fixed_replay'])
    f=R.parent/'results'/'cohort_replay.json';p=f.with_suffix('.tmp');p.write_text(json.dumps(out,indent=2)+'\n');p.replace(f)
    print('All',sum(len(g) for g in out['groups'].values()),'ordered training groups agree under both hash seeds.',flush=True)
if __name__=='__main__':main()
