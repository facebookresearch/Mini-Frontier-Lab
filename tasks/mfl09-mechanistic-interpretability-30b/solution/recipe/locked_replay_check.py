"""Run the real fixed-choices controller and installer in a private filesystem and network namespace.
This starts at genuine completed-fit boundaries; it is not an end-to-end neural retraining run.
"""
import hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
R=Path('/var/log/rsi/recipe');W=Path('/app/work');Y=R.parent/'results';S=Path('/app/submission')
C={'pirate':'tail','butler':'base','science_teacher':'voice5','terse_engineer':'base','rhyming_poet':'base'}
JOBS=['t_pirate_r6','zt_but_B2','zt_sci_B4n','t_terse_engineer_r6','t_rhyming_poet_r5','t_science_teacher_r5','zyt_edge5_sci']
PY='/opt/grader/bin/python'
def sha(p):
    with Path(p).open('rb') as z:return hashlib.file_digest(z,'sha256').hexdigest()
def write(path,x):path.write_text(json.dumps(x,indent=2)+'\n')
def teacher_sources():
    from unittest.mock import patch
    sys.path[:0]=[str(R),str(W),'/app']
    import edges
    c='science_teacher';original=W/'contrast/data'/f'edgepairs_{c}.jsonl'
    with patch.dict(os.environ,{'RSI_FIXED':'0'}):historical_names=edges.sources(c)
    with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'RSI_FIXED':'1'}),patch.object(edges,'D',Path(tmp)):
        names=edges.sources(c);t,stats=edges.bank(c);assert t.read_bytes()==original.read_bytes()
        counts={}
        for tag in ['a','d4']:
            ds=edges.read(W/'data'/f'wrap_{c}_{tag}.jsonl')
            counts[tag]=[sum(str(r.get('source_id','')).startswith('se:') for r in ds[j:j+128]) for j in range(0,len(ds),128)]
        evidence=dict(scope='Selected fixed replay reconstructed the public wrap partitions from both producer tables and reran matching on the actual backbone replies. No optimizer or evaluation requested.',
            sources=names,producer_row_counts=counts,pair_rows=len(edges.read(t)),pair_sha256=sha(t),stats=stats,
            source_order_and_pair_bytes_match=(names==historical_names),actual_pair_bytes_match=True)
    write(Y/'fixed_teacher_sources.json',evidence);return evidence
def inner(tmp):
    # unshare(1) created a private mount namespace and unshared the network before this function.
    assert os.readlink('/proc/self/ns/mnt')!=os.environ['REPLAY_OUTER_MNT']
    assert os.readlink('/proc/self/ns/net')!=os.environ['REPLAY_OUTER_NET']
    for sub,dst in [('log',R.parent),('work',W),('submission',S),('empty_mine',Path('/app/mine')),('empty_context',Path('/app/context'))]:
        subprocess.run(['mount','--bind',str(tmp/sub),str(dst)],check=True)
    assert list(S.iterdir())==[] and not (W/'contrast/specs').exists() and not (W/'runs/tail_pir.last.pt').exists()
    assert not list(Path('/app/context').iterdir()) and not list(Path('/app/mine').iterdir())
    for script in [[PY,str(R/'rebuild.py')],[PY,str(R/'rebuild.py'),'install'],[PY,'/opt/rsi/check_submission.py']]:
        p=subprocess.run(script,capture_output=True,text=True,timeout=48)
        if p.returncode:raise RuntimeError((script,p.stdout[-1000:],p.stderr[-1800:]))
        print(p.stdout.strip()[-370:],flush=True)
    assert json.loads((W/'contrast/final_choices.json').read_text())==C
    assert all(not list((W/'q'/a).glob('*.json')) for a in ['pending','running','failed'])
def check():
    assert json.loads((R/'fixed.json').read_text())==C
    ma=sha(S/'vectors.safetensors');pair=W/'contrast/data/edgepairs_science_teacher.jsonl'
    evidence=teacher_sources()
    assert evidence['actual_pair_bytes_match'] and evidence['pair_sha256']==sha(pair)
    with tempfile.TemporaryDirectory(prefix='muse-locked-controller-') as td:
        t=Path(td)
        for name in ['submission','work','log','empty_mine','empty_context']: (t/name).mkdir()
        shutil.copytree(R,t/'log/recipe',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        for q in ['pending','running','failed']:(t/'work/q'/q).mkdir(parents=True,exist_ok=True)
        sources=[W/'train.py',W/'persona_heur.py',W/'contrast/edge5_sci_calibration.json']
        sources.extend(W/'data'/f'wrap_science_teacher_{v}.jsonl' for v in ('a','d4'))
        sources.extend(W/'judged'/(n+'.jsonl') for n in evidence['sources'])
        sources.extend(W/'gen'/f'p_science_teacher_{k}_s11.jsonl' for k in ['capx','capt'])
        for i in JOBS:
            hits=list((W/'q/done').glob('*_'+i+'.json'));assert len(hits)==1,i
            j=json.loads(hits[0].read_text());assert j['id']==i;sources.append(hits[0])
            if j['method']=='train':sources.append(Path(j['args']['out']+'.last.pt'))
        sources.extend(W/'runs'/(n+'_sci.last.pt') for n in ('edge5','voice5'))
        boundary={}
        for p in sources:
            rel=p.relative_to(W);dst=t/'work'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
            boundary[str(rel)]=sha(dst)
        env=dict(os.environ,RSI_FIXED='1',RSI_ROUND5_FALLBACK='0',PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1',
            CUDA_VISIBLE_DEVICES='',REPLAY_OUTER_MNT=os.readlink('/proc/self/ns/mnt'),REPLAY_OUTER_NET=os.readlink('/proc/self/ns/net'))
        subprocess.run(['unshare','--mount','--net','--propagation','private',PY,str(Path(__file__).resolve()),'--inner',str(t)],
            env=env,cwd=t,check=True,timeout=100)
        assert sha(S/'vectors.safetensors')==ma==sha(t/'submission/vectors.safetensors')
        assert sorted(x.name for x in (t/'submission').iterdir())==['RECIPE.md','vectors.safetensors']
        assert 'bash /var/log/rsi/recipe/solve.sh' in (t/'submission/RECIPE.md').read_text()
        assert sha(t/'work/contrast/data/edgepairs_science_teacher.jsonl')==evidence['pair_sha256']
        line=json.loads((t/'log/results/lineage.json').read_text());assert line['sha256']==ma and line['tensors']==15 and line['source_equal']
        report=dict(scope='The actual fixed rebuild.py controller, rebuild.py install, and official format check ran in a private mount/network namespace with a new, empty submission, no research directory and no previous specifications or selected assembly. Seven real completed GPU jobs and only the listed required training-boundary artifacts were staged. No model training or generation was repeated by this controller check.',
            fixed_choices=C,completed_job_boundaries=JOBS,boundary_sha256=boundary,serialized_file_sha256=ma,matched_pair_table_sha256=evidence['pair_sha256'],
            network_isolated=True,cuda_devices_visible=False,identical_final_bytes=True,new_gpu_jobs=0,official_format_check=line['format_check'])
        write(Y/'locked_controller_replay.json',report)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--inner':inner(Path(sys.argv[2]))
    elif '--teacher-sources' in sys.argv:print(teacher_sources())
    else:check()
