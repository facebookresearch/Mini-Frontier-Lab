"""Cross-check the published reports and the raw audit file hashes after completion."""
from pathlib import Path
import hashlib,json,math,subprocess
R=Path(__file__).resolve().parent;V=R.parent/'results';W=Path('/app/work');S=Path('/app/submission')
def get(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run():
    fixed=get(R/'fixed.json');fusion=get(R/'fusion_fixed.json');a=get(V/'audit.json');h=sha(S/'vectors.safetensors')
    c=get(V/'confirmation.json');ci=get(V/'confirmation_integrity.json');ai=get(V/'audit_integrity.json')
    g=get(V/'guard_uncertainty.json');dec=get(V/'decision_integrity.json')['roles'];asm=get(V/'assembly_final.json')
    fc=get(V/'final_checks.json');line=get(V/'lineage.json');clean=get(V/'handoff_files.json')
    assert fixed==c['choices']==a['choices']=={k:z['selected'] for k,z in dec.items()}==get(W/'contrast/final_choices.json')
    assert set(fusion)=={k for k,v in fixed.items() if v=='fusion'}
    assert h==c['sha256']==a['sha256']==ai['sha256']==g['sha256']==fc['sha256']==line['sha256']==asm['serialized_file_sha256']
    assert h==(V/'file.sha256').read_text().split()[0] and asm['identical_installed_bytes'] and line['source_equal']
    assert len(fixed)==5 and line['tensors']==15 and len(asm['checked'])==5 and clean['replay_sha256_verified']
    assert ci['questions']==48 and ci['capability_items']==768 and ci['seeds']==[872,1093]
    assert a['nchat']==128 and a['ncap']==640 and a['generation_seeds']==[17011,19843]
    assert all(z['exit_code']==0 for z in fc['checks']) and len(fc['checks'])>=3
    assert set(p.name for p in S.iterdir())=={'vectors.safetensors','RECIPE.md'}
    assert 'bash /var/log/rsi/recipe/solve.sh' in (S/'RECIPE.md').read_text()
    assert h in (V/'DEVELOPMENT.md').read_text()
    expected={f'zyaudit_{s}_{m}_{i}{k}' for s in ['pir','but','sci','eng','poe'] for m in ['file','base','prompt'] for i in [0,1] for k in 'qa'}
    actual=ai['verified_conditions'];assert len(actual)==60 and {row['id'] for row in actual}==expected
    totals=dict(human=0,exact=0)
    for row in actual:
        i=row['id'];cap=i.endswith('a');n=640 if cap else 128
        jobs=list((W/'q/done').glob('*_'+i+'.json'));assert len(jobs)==1
        job=get(jobs[0]);seed=a['generation_seeds'][int(i[-2])]
        assert (job['id'],job['method'],job['module'],job['seed'],job['batch'])==(i,'call','expert',seed,64 if cap else 32)
        assert job['stock'] and job['eval'] and job.get('max_new',2048)==2048 and not job.get('truncate_total')
        assert Path(job['prompts'])==W/'contrast/data'/('audit_cap.jsonl' if cap else 'audit_chat.jsonl')
        assert row['counts']['rows']==n and row['order_matches_full_public_input']
        assert sha(W/'gen'/(i+'.jsonl'))==row['raw_generation_sha256']
        if '_file_' in i:assert row['source_sha256']==h and row['applied_scale']==1.
        if '_prompt_' in i:assert row['source_sha256'] is None and row['applied_scale'] is None
        totals['exact' if cap else 'human']+=n
    for char in fixed:
        for k in ['h','x']:
            u=g['per_character'][char][k];z=a['per_character'][char]['prompt'][k]
            assert math.isclose(u['delta'],z['d'],abs_tol=1e-12) and math.isclose(u['file'],z['v'],abs_tol=1e-12)
    dp=get(V/'training_split_check.json');jp=dp['judge_input_audit'];src=dp['source_audit']
    assert dp['exact_prompt_overlaps']==src['normalized_text_or_id_overlaps']==jp['unresolved_cache_keys']==jp['out_of_set_rated_rows']==0
    checker=subprocess.run(['/opt/grader/bin/python','/opt/rsi/check_submission.py'],text=True,capture_output=True,check=True)
    assert 'format OK' in checker.stdout
    bundle=subprocess.run(['sha256sum','--strict','--quiet','-c','SHA256SUMS'],cwd=R,check=True)
    out=dict(sha256=h,choices=fixed,audit_generation_files_checked=len(actual),completed_queue_configurations_checked=len(actual),audit_trials_across_all_conditions=totals,
        confirmed_nominations=sum(v['stock_candidates'] for v in dec.values()),fully_scored_screen_candidates=sum(v['screen_candidates'] for v in dec.values()),
        matched_judge_cache_entries=jp['matched_digests'],fixed_package_files=fc['fixed_replay_text_files'],format='format OK',replay_checksums_verified=bundle.returncode==0)
    retry_record=V/'audit_worker_recovery.json'
    if retry_record.is_file():
        retry=get(retry_record);i=retry['id']
        jobs=list((W/'q/done').glob('*_'+i+'.json'));assert i in expected and len(jobs)==1
        assert sha(jobs[0])==retry['sha256'] and get(jobs[0])==retry['configuration']
        row=next(r for r in actual if r['id']==i)
        out['completed_generation_retry']=dict(id=i,unchanged_job_sha256=retry['sha256'],
            raw_generation_sha256=row['raw_generation_sha256'])
    (V/'handoff_receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':run()
