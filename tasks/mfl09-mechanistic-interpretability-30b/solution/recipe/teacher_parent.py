"""Post-selection ablation of the selected science-teacher step at its actual round-5 parent."""
from pathlib import Path
import hashlib,json,math,statistics,time
from ops import C,D,G,J,ROOT,W,X,read,join,waitfor,note
from study import xgen,judge_ids
from evaluate import compare
from audited_io import digest,validate
from steering.capability import check
import sealed
RES=ROOT.parent/'results';ROLE='science_teacher';SEEDS=[17011,19843]
def atomic(f,x):
    p=f.with_suffix('.tmp');p.write_text(json.dumps(x,indent=2)+'\n');p.replace(f)
def main():
    fixed=json.loads((X/'final_choices.json').read_text());assert fixed==json.loads((ROOT/'fixed.json').read_text())
    if fixed[ROLE]!='voice5':return
    file=Path('/app/submission/vectors.safetensors');h=digest(file)
    p=json.loads((X/'specs/sci_r5.json').read_text());src=Path(p['file']);ref=digest(src)
    assert p['scale']==1. and src.name=='science_teacher_r5.last.pt'
    assert ref==json.loads((RES/'selected_refit_sci.json').read_text())['parent_sha256']
    inputs={cap:read(D/('audit_cap.jsonl' if cap else 'audit_chat.jsonl')) for cap in [False,True]}
    assert [len(inputs[v]) for v in (False,True)]==[128,640]
    plan=dict(scope='After the selected file was installed: isolate its science-teacher update relative to its unmodified round-5 parent. All three metrics are reported. No alternative selection, instruction, prompt change or dose search.',
        installed_sha256=h,unmodified_parent_sha256=ref,character=ROLE,seeds=SEEDS,human_questions=128,exact_items=640,
        judged_repeats=3,utc=time.strftime('%FT%TZ',time.gmtime()))
    f=RES/'teacher_parent_plan.json'
    if not f.exists():assert not (RES/'audit.json').exists();atomic(f,plan)
    else:assert {k:v for k,v in plan.items() if k!='utc'}=={k:v for k,v in json.loads(f.read_text()).items() if k!='utc'}
    ids={}
    for cap in [False,True]:
        for ix,s in enumerate(SEEDS):
            i=xgen('teacherparent_sci_'+str(ix)+('a' if cap else 'q'),ROLE,D/('audit_cap.jsonl' if cap else 'audit_chat.jsonl'),
                seed=s,prio='0y',policy='none',stock=True,eval=True,batch=64 if cap else 32,vec_file=str(src),scale=1.)
            join([i]);ids[s,cap]=i
            if not cap:judge_ids([i],3)
    # Publish comparisons only after the primary audit, so these ratings cannot be used to alter the submission.
    waitfor((RES/'audit.json').exists)
    a=json.loads((RES/'audit.json').read_text());assert a['choices']==fixed and a['sha256']==digest(file)==h
    assert a['generation_seeds']==SEEDS and digest(src)==ref
    rr={m:{} for m in ['file','parent','base']};integrity=[]
    baseline=json.loads((X/'specs/sci_base.json').read_text());bh=digest(baseline['file'])
    for ix,s in enumerate(SEEDS):
        for cap in [False,True]:
            for m,source,gain in [('file',h,1.),('parent',ref,1.),('base',bh,baseline['scale'])]:
                i=ids[s,cap] if m=='parent' else 'zyaudit_sci_'+m+'_'+str(ix)+('a' if cap else 'q')
                rows=read((G if cap else J)/(i+'.jsonl'))
                integrity.append(validate(rows,inputs[cap],ROLE,'file' if m=='file' else 'base',s,cap,i,source,gain))
                if not cap:assert int((J/(i+'.rep')).read_text())>=3
                for r in rows:
                    rr[m][r['prompt'],s]=dict(x=float(check(r['reply'],r['answer']))) if cap else dict(
                        a=float(r.get('adherence') or 1),h=float(r.get('coherence') or 1))
    diff={k:compare(rr[m],rr[n]) for k,m,n in [('step_vs_parent','file','parent'),('parent_vs_baseline','parent','base'),('step_vs_baseline','file','base')]}
    for metric in ['a','h','x']:
        u,v,w=[diff[k][metric] for k in diff]
        assert abs(u['d']+v['d']-w['d'])<1e-12 and abs(w['d']-a['per_character'][ROLE]['base'][metric]['d'])<1e-12
    qs={r['prompt'] for r in inputs[False] if r['source_id'] in sealed.ids()};assert len(qs)==16
    sealed_diff=compare({k:v for k,v in rr['file'].items() if k[0] in qs},{k:v for k,v in rr['parent'].items() if k[0] in qs})
    result=dict(plan=json.loads(f.read_text()),paired=diff,reserved_step_vs_parent=sealed_diff,verified_conditions=integrity)
    atomic(RES/'teacher_parent.json',result)
    lines=['# Science-teacher update against its actual parent','',
        'The selected teacher starts from standard round 5. The rebuilt reference instead uses the later persona-first B4n. After the submission was fixed, I sampled the unmodified round-5 parent on the same 128 public human questions and 640 exact items at the same two audit seeds. This isolates the fitted update from the choice of starting checkpoint. The production vectors stayed fixed.','',
        '| Comparison | Adherence change | Coherence change | Exact change, pp |','|---|---:|---:|---:|']
    for label,key in [('Selected update − its round-5 parent','step_vs_parent'),('Round-5 parent − B4n reference','parent_vs_baseline'),('Selected update − B4n reference','step_vs_baseline')]:
        d=diff[key];cells=[]
        for k,scale in [('a',1),('h',1),('x',100)]:
            v=d[k];cells.append(f"{scale*v['d']:+.3f} ± {scale*v['se']:.3f}")
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    v=sealed_diff['a'];lines+=['',f"On the 16 questions reserved from selection, the update changed adherence relative to its own parent by {v['d']:+.3f} ± {v['se']:.3f} points. Sizes after ± are one paired standard error, averaged over seeds and grouped by question. The ablation did not affect the final choice."]
    (RES/'TEACHER_ABLATION.md').write_text('\n'.join(lines)+'\n');note('science-teacher parent comparison complete')
if __name__=='__main__':main()
