"""Compact receipts for the later methods; data-free recovery scripts can reconstruct the pipeline stages."""
from live import *
from evidence import E,write,ss
L=E.parent
def run():
 rows=read(R/'selection/manifest.json',{}).get('rows',[]);sel={r['s']:r for r in rows};outs=[read(f,{}) for f in (R/'outcomes').glob('*.json')]
 stages={'cardmeta':'card-admit','plaincardmeta':'plaincard-admit','docmeta':'doc-admit','sedfastmeta':'sedfast-admit','nrepairmeta':'nrepair-admit','fproofmeta':'fproof-admit','semmeta':'sem-admit','bindingmeta':'binding-admit','typedmeta':'typed-admit','editmeta':'edit-admit','upmeta':'up-admit','derivedmeta':'derive-admit','sealmeta':'seal-admit','clarifymeta':'clarify-admit','nativemeta':'adm'}
 rec=[]
 for d,a in stages.items():
  for f in (R/d).glob('*.json'):
   x=read(f,{});s=f.stem;dg=x.get('dg','');ad=read(R/a/f.name,{});w=[ss.classify(v) for v in outs if v.get('slug')==s and v.get('dg')==dg]
   note=x.get('reason',x.get('error',x.get('disposition','')))
   if not note and x.get('reviews'):note=x['reviews']
   if not note and x.get('verdicts'):note=x['verdicts']
   rec.append(dict(stage=d,slug=s,method=method(s),passed=x.get('ok'),source_hash=x.get('orig',''),candidate_hash=dg,exact_admission=bool(dg and ad.get('dg')==dg and ad.get('ok')),in_delivery=bool(dg and sel.get(s,{}).get('dg')==dg),S=w.count('S'),F=w.count('F'),U=w.count('U'),reason=str(note).replace('\n',' ')[:340]))
 write('revision-ledger',rec,['stage','slug','method','passed','source_hash','candidate_hash','exact_admission','in_delivery','S','F','U','reason'])
 exactq=[(f.parent.name,f.stem,read(f,{})) for f in (R/'qstraight').glob('*/*.json')];qv=[dict(slug=s,dg=g,ok=v.get('ok'),original=g==read(R/'adm'/(s+'.json'),{}).get('dg'),in_delivery=sel.get(s,{}).get('dg')==g) for s,g,v in exactq];write('independent-compact-qwen',qv,['slug','dg','ok','original','in_delivery'])
 probes=[read(f) for f in (R/'native-objections').glob('*.json')];nv=[read(f) for f in (R/'native-review').glob('*/*.json') if read(f,{}).get('observations')];metas=[read(f) for f in (R/'nativemeta').glob('*.json')]
 rv=['|Task|Actual targeted outcomes|What this check decides|','|---|---:|---|']
 for x in sorted(probes,key=lambda v:v['s']):
  rv.append(f"|{x['s']}|{x['count']}|{x['observation']}|")
 spec='\n'.join(rv)
 t='The pinned binutils/linker, HarfBuzz/TrueType and ICU routines use a different source of difficulty: the solver must install a native declarative artifact accepted by a real host. Their separate pure models specify the actual semantics. The compiler/shaper and an in-process Python simulation do not share the algorithm for evaluating the artifact.\n\n'
 t+='|Native target|Folders constructed|Passed original admission|Native/reference cases|Caught alternative implementations|Qwen solved / finished (all development versions)|\n|---|---:|---:|---:|---:|---:|\n'
 for m in ('ldpolicy','fontshape','icupolicy'):
  xs=[(f.stem,x) for f in (R/'meta').glob('*.json') if (x:=read(f,{})).get('method')==m];o=[ss.classify(v) for v in outs if v.get('method')==m]
  t+=f"|{m}|{len(xs)}|{sum(read(R/'adm'/(s+'.json'),{}).get('ok',False) for s,x in xs)}|{sum(x.get('comparisons',x.get('small_agreement',0)) for s,x in xs)}|{sum(sum(k>0 for k in x.get('mutants',[])) for s,x in xs)}|{o.count('S')} / {o.count('S')+o.count('F')}|\n"
 t+='\nExecuting individual negative reviews materially changed the diagnosis. Among '+str(len(nv))+' follow-up whole-task evidence-aware readings of specialist projects, '+str(sum(z.get('ok',False) for z in nv))+' voted pass. '+str(len(metas))+' originals qualified for a separate multi-evidence specification decision: clean independently transcribed input guard, clean artifact/role check, and fresh whole-project acceptance plus another positive reader or a directly refuted earlier objection. A passed concrete example alone is not such a decision.\n\n'+spec+'\n'
 a=read(R/'sedfastmeta/heredoc-quote-rewind.json',{})
 if a:t+=f"\nThe first sed semantic repair was correct on 354 varied documents. An allowed 1,600-line, almost 192 KiB block exposed {a['slow_cpu']} seconds of CPU time against its public 10-second limit. A new buffer algorithm measured {a['fast_cpu']} seconds on exactly that block, matched {a['cases']} semantic/scale checks, and adds the timing witness to the actual verifier. Earlier timing-confirmed versions are excluded.\n"
 bb=[read(f) for f in (R/'cardmeta').glob('*.json')];tt=sum(v.get('measure',{}).get('assignments',0) for v in bb);t+=f"\nFor {sum(bool(v.get('measure')) for v in bb)} factor-card revisions, summing the emitted per-plan components or stopping at the first illegal component reproduced the public scorer on {tt:,} independent assignments. An initial AST transformation erroneously rewrote a nested function's return in the Maven project; the harness caught it before delivery. The repaired AST visit leaves nested helper bodies untouched. Some second-stage descriptions adopted the reviewer's prose or treated an illustrative size as universal. The publisher excludes debate about a prior review/ticket; I also tried a fresh writer which sees only public code and an example, with a separately executed holdout input guard. These are local measurements, not guarantees against further omissions.\n"
 lex=[read(f) for f in (R/'lexpairs').glob('*.json') if read(f,{}).get('format')=='two-only'];t+=f"\nA separate close-name retrieval pass compared the actual procedures of {len(lex)} co-selected pairs individually. It classified {sum(v['dup'] for v in lex)} as near duplicates. Common target/runtime was not taken as proof of equivalence.\n"
 ds=[read(f,{}) for f in (R/'docmeta').glob('*.json')];t+=f"\nA final consistency pass repaired stale installer docstrings and generator return annotations copied onto non-generator score functions. AST rewriting preserved executable arithmetic. We reran the component-vs-score recomposition and whole-project reading: {sum(v.get('ok',False) for v in ds)}/{len(ds)} completed local decisions passed, with fresh admission required before selection. For the phi/XDR/libtool cases we wrote task-specific wording from the actual cost branches.\n"
 controlled=['exact-native-link','exact-native-font-proof','native-icu-pair','ledger-spec-repair','sed-semantic-repair','four-clean-sensor'];t+='\n|Exact cohort|Task hashes|Agent runs launched|Solves|Finished failures|Other endings|No result receipt yet|\n|---|---:|---:|---:|---:|---:|---:|\n'
 for lab in controlled:
  j=read(R/'cohorts'/lab/'out/manifest.json',{});d=read(R/'cohorts'/lab/'digests.json',{});v=[ss.classify(o) for o in outs if o.get('batch')==lab];n=len(j.get('tasks',[]))*len(j.get('seeds',[]));t+=f"|{lab}|{len(d)}|{n}|{v.count('S')}|{v.count('F')}|{v.count('U')}|{max(0,n-len(v))}|\n"
 t+='\nThese late cohorts were dispatched once the specific revised folders had a real admission. A zero denominator means no finished measurement for that cohort before the snapshot.\n'
 (L/'NATIVE_AND_CERTIFICATES.md').write_text(t)
if __name__=='__main__':run()
