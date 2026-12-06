cat > late_measures.py <<'PY'
from collections import Counter,defaultdict
from pathlib import Path
import csv,dateutil,statistics,sys,json,time,hashlib
from pack import R,dg
from sample import read,stats
from final_report import LOG,table
from select_rules import qverdict,geth

def make():
 jr=[];tsv=[];classes=defaultdict(Counter);scope=defaultdict(list);res=stats();states={q.stem:read(q) for q in (R/'stats').glob('*.json')};out=Path('/app/output/tasks');selected={p.name for p in out.iterdir() if p.is_dir()};jobs_per=Counter()
 def receipt(k,n,h,verdict,count,what=''):tsv.append((k,n,h,verdict,count,what))
 for f in (R/'sql-batches').glob('*/*/*.json'):
  j=read(f)
  if 'rows' not in j:continue
  origin=j['origin'].split('-')[0];r=Counter(x['status'] for x in j['rows']);classes[origin].update(r);jobs_per[origin]+=1
  if j['origin']=='reference' and (r['producer'] or r['answer']):scope['bad reference'].append(j['task'])
  if origin!='reference' and r['answer']:scope['student mismatch'].append(j['task'])
  receipt('client-batch-'+origin,j.get('task'),j.get('hash'),dict(r),len(j.get('rows',[])),j.get('origin'))
 restored=[read(x) for x in (R/'profile-recovery').glob('*/*/results.json')];sep=[read(x) for x in (R/'sql-batches').glob('*/*/separation.json')];diags=[read(x) for x in (R/'diagnostic-crosswalk').glob('*/*/matches.json')];dec=Counter(read(x).get('verdict') for x in (R/'diagnostic-crosswalk').glob('*/*/review.json'));appl=list((R/'diagnostic-crosswalk').glob('*/*/applied'));old=[read(x) for x in (R/'old-compat').glob('*/*.json')];al=read(R/'structural-cores/findings.json');qr=Counter(read(x).get('ok') for x in (R/'lateqa').glob('*.json'))
 for f in (R/'lineage').glob('*/*.json'):
  if f.parent.name=='compiles':continue
  j=read(f)
  if 'records' in j:receipt('native-source-and-public-c',j['task'],j['hash'],f"{j['matching']}/{j['records']} agree",j['records'],f"C={j['regenerated_c_is_public']}; ELF={j['recompiled_binary_is_public']}; verifier={j['public_binary_is_verifier']}")
 for j in old:receipt('old-client-regression',j['task'],j['hash'],j['ok'],j['compared'],f"differences={len(j['differences'])}")
 for f in (R/'scope').glob('*.json'):
  j=read(f)
  if 'hash' in j:receipt('native-workload-'+j['family'],j['task'],j['hash'],j['ok'],j['tested'],j['state'])
 for f in (R/'wrapper-proof').glob('*/*.json'):
  j=read(f);receipt('public-direct-wrapper',j['task'],j['hash'],j['status'],1,f"{j['seconds']}s")
 for f in (R/'learner-transfer').glob('*.json'):
  j=read(f);receipt('other-core-learner-transfer',j['recipient'],j['recipient_hash'],j['state'],1,j['donor'])
 for f in (R/'lineage-review').glob('*/*.json'):
  j=read(f);receipt('measured-adverse-review',j['task'],j['hash'],j['fully_refuted'],len(j['decisions']),j['prior_reader'])
 for f in (R/'diagnostic-crosswalk').glob('*/*/matches.json'):
  j=read(f);od=f.parent;rv=read(od/'review.json');receipt('observed-diagnostic-text',od.parent.name,j['hash'],rv.get('verdict','no full verdict'),len(j['templates']),f"actual cases={j['examined_cases']}; uncovered literal candidates={sum(not x['all_fragments_in_public'] for x in j['templates'])}")
 for f in (R/'profile-recovery').glob('*/*/results.json'):
  j=read(f);receipt('recovered-generator-scope',f.parent.parent.name,j['new'],'previous successes preserved',j['measured']['original_success_unchanged'],f"formerly undefined={j['measured']['empty_ranges_rescued']}")
 for f in (R/'lateqa').glob('*.json'):
  j=read(f);receipt('independent-repaired-spec',f.stem,j['hash'],j['ok'],len(j.get('crosswalk',[])))
 # Compare variants only within an original problem, using CURRENT exact editions and explicit review denominators.
 paired=defaultdict(Counter);bycore=defaultdict(dict)
 for n,s in states.items():bycore[s.get('core',n)][s['fam']]=(n,s['hash'])
 for core,variants in bycore.items():
  for parent,child in [('archive','fieldbook'),('scan','coupled'),('campaign','campaign-long'),('archive','repo')]:
   if parent not in variants or child not in variants:continue
   a,b=variants[parent],variants[child];x=paired[(parent,child)];x['both']+=1;qa=qverdict(*a)[0];qb=qverdict(*b)[0];ad=geth('adm',*a).get('ok') is True and geth('adm',*b).get('ok') is True;x['both_adm']+=ad
   if qa is not None and qb is not None:
    x['both_spec']+=1;x['pp']+=(qa is True and qb is True);x['pn']+=(qa is True and qb is False);x['np']+=(qa is False and qb is True);x['nn']+=(qa is False and qb is False)
   for label,t in [('a',a),('b',b)]:
    for _,v in res.get(t,[]):x[label+v]+=1
  
 v=['## Follow-up comparisons and measured failure cases',table(['SQL query examined','exact implementations','batches correct','answer mismatch','producer failure','screen CPU limit','unstable'],[[k,jobs_per[k],c['pass'],c['answer'],c['producer'],c['limit'],c['unstable']] for k,c in sorted(classes.items())]),f"Deterministic SQL batch study: 0–3 documents, repeated payloads under different IDs, independent public-profile seeds/levels and signed 64-bit keys including values beyond binary64 exactness. Reference/program disagreement and a producer exception were retried on the exact input. Screen CPU interruptions did not count as incorrect. {len(set(scope['bad reference']))} reference editions had genuine reproducible problems in this panel. {len(restored)} repaired generators preserve all first successful draws in code, retrying only the specific empty integer interval exception at the same level, and use a separately checked legal fallback. Across repair validation {sum(j['measured']['original_success_unchanged'] for j in restored)} successful original draws compared equal and {sum(j['measured']['empty_ranges_rescued'] for j in restored)} originally undefined draws became valid. The original solution passed all prior and repaired client batches after each accepted repair. {len(sep)} learner separations were verified with the exact original artifact; a strengthened copy preserves old checks and adds only within-contract jobs. This is not an additional completed rollout.",table(['within-core current-edition comparison: parent → child','pairs','both admitted','both reviewed','both spec +','parent + / child –','parent – / child +','both –','parent Qwen solved/finished','child Qwen solved/finished'],[[a+' → '+b,x['both'],x['both_adm'],x['both_spec'],x['pp'],x['pn'],x['np'],x['nn'],f"{x['aS']}/{x['aS']+x['aF']}",f"{x['bS']}/{x['bS']+x['bF']}"] for (a,b),x in sorted(paired.items())]),'This is paired by current core, not a randomized treatment: in particular the fieldbook arm intentionally oversampled adverse guides. Unobserved votes are not passes or failures. Each parent and child competes for one delivery slot.',f"Diagnostic formatting check: {len(diags)} admissible manual projects examined; {sum(bool(j['templates']) for j in diags)} with actually compared error/warning leaf strings mapped to precise AST sites, {sum(any(not a['all_fragments_in_public'] for a in j['templates']) for j in diags)} with a possible missing public literal. The lexical test can flag fully specified generic templates. Independent contextual verdicts {dict(dec)}; {len(appl)} documentation amendments passed a second source-grounded review and were repackaged. Adverse current diagnostic decisions veto selection even if normal admission succeeds.",f"Prior-release compatibility: {sum(j['ok'] for j in old)}/{len(old)} latest/exact-version records passed all old workflows ({sum(j['compared'] for j in old)} compared). This is in addition to the failed pre-fix difference-cursors run in the guard-fix certificate, which diagnosed the shared new-release failure. All fieldbooks are independently scheduled for worked-doc replay. Post-repair full-task independent reviews {qr[True]}/{sum(qr.values())} positive so far. Alpha-normalized native/Python program comparison examined {sum(al.get('counts',{}).values())} (core, family) sources and found {len(al.get('clusters',[]))} new cross-core exact structural clusters. Distinct syntax alone does not prove distinct work."]
 f=LOG/'method-receipts.tsv';tmp=f.with_suffix('.tmp');
 with tmp.open('w') as t:
  w=csv.writer(t,delimiter='\t');w.writerow(['check','task','hash','result','units','scope']);w.writerows(sorted(tsv,key=lambda x:(str(x[0]),str(x[1]),str(x[2]),str(x[4]))))
 tmp.replace(f);return '\n\n'.join(v),dict(bad=len(set(scope['bad reference'])),rep=len(restored),sep=len(sep),n_diag=len(diags),risk=sum(any(not a['all_fragments_in_public'] for a in j['templates']) for j in diags),added=len(appl),rg=sum(j['ok'] for j in old),rn=len(old),all_sources=sum(al.get('counts',{}).values()),clusters=len(al.get('clusters',[])),oldpres=sum(j['measured']['original_success_unchanged'] for j in restored),recovered=sum(j['measured']['empty_ranges_rescued'] for j in restored),sql_impl=sum(jobs_per.values()),sql_jobs=sum(sum(c.values()) for c in classes.values()),latepos=qr[True],latetot=sum(qr.values()))
if __name__=='__main__':print(make()[1])
PY
sed -i 's/import csv,dateutil,statistics/import csv,statistics/' late_measures.py
python3 - <<'PY'
from pathlib import Path
p=Path('research_measures.py');s=p.read_text().replace(" (LOG/'METHOD-DETAILS.md').write_text", " from late_measures import make as late_audit\n extra,late=late_audit();v.append(extra)\n (LOG/'METHOD-DETAILS.md').write_text");s=s.replace(" return {'coupled':len(cs)"," return {**late,'coupled':len(cs)");p.write_text(s)
p=Path('report_write.py');s=p.read_text();s=s.replace('Current selection ablation (same eligible pool, measured exact hashes):', '''- **Same-core comparisons and late failures.** The paired parent→child table in METHOD-DETAILS.md reports denominators for both-admitted and both-reviewed pairs, the four joint quality outcomes, and actual finished Qwen comparisons. A separate SQLite client panel evaluated {detail['sql_impl']} exact reference/learner queries across {detail['sql_jobs']} batches with several permissible ID/value distributions. It exposed {detail['bad']} original reference editions with repeated failures and {detail['sep']} verified learner separation(s). Generator fixes leave every successful original draw unchanged: {detail['oldpres']} prior successful draws matched byte-for-byte after canonical JSON encoding, {detail['recovered']} previously invalid ones now worked, {detail['rep']} editions repaired. The step-ratio optimizer learner query failed on two public-profile jobs despite passing all original checks; the unaltered reference handled both and the augmented edition retained the old suite. These are controlled replays, not new votes. The later source/diagnostic crosswalk examined {detail['n_diag']} manual editions: {detail['risk']} were flagged for potentially missing compared text and {detail['added']} received a twice-reviewed amendment. The wider old-release compatibility sweep passed {detail['rg']}/{detail['rn']} edition checks. Specific dynamic source review on repaired tasks: {detail['latepos']}/{detail['latetot']} positive. A lexical/algebraic screen of {detail['all_sources']} source/family pairs found {detail['clusters']} additional exact normalized cross-core clusters; it cannot establish semantic uniqueness. Compact supporting records: [method-receipts.tsv](method-receipts.tsv).

Current selection ablation (same eligible pool, measured exact hashes):''');s=s.replace('The current delivery contains **', 'The delivery contains **');s=s.replace('An unresolved negative review or concrete execution failure blocks selection.', 'An unresolved negative review or concrete execution failure blocks selection.');s=s.replace('Binary-only interim releases are penalized.', 'The final policy requires a positive exact-edition local specification review, with unresolved adverse reviews and failed execution checks vetoing selection. Binary-only interim releases are penalized.');p.write_text(s)
PY
python3 -m py_compile research_measures.py late_measures.py report_write.py
python3 report_write.py
python3 save_code.py