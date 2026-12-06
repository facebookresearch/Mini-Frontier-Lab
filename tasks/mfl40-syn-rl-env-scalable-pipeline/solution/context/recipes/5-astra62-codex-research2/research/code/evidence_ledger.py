"""Compact receipts, same-version selection ablations and censored per-arm rollout outcomes. No task contents."""
from pathlib import Path
from collections import Counter,defaultdict
import json,csv,time,sys,re,os,statistics,random,hashlib
from pack import R,dg
from sample import read,stats
from select_rules import qverdict,geth,duplicates,branchscore
from final_report import LOG,OUT,table,ratio
def dump(p,header,rows):
 t=p.with_suffix('.writing')
 with t.open('w') as f:
  w=csv.writer(f,delimiter='\t');w.writerow(header);w.writerows(rows)
 t.replace(p)
def loads(p):
 if not p.exists():return []
 with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def write_ledger():
 snap=read(R/'REPORT-CUTOFF.json');snapmap={(a['batch'],a['task'],a['seed']):a for a in snap.get('rows',[])};now=snap.get('epoch') or time.time();date=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime(now));stmap={p.stem:read(p) for p in (R/'stats').glob('*.json')}
 af=LOG/'admission-receipts.tsv';old={r['task_hash']:r for r in loads(af)};ar=[]
 for p in (R/'checks').glob('*/check_results/*/task.json'):
  j=read(p);n=p.parent.name;h=j.get('task_sha256');fam=stmap.get(n,{}).get('fam',read(R/'work'/(n+'.info')).get('fam','?'))
  if not h:continue
  score=(j.get('admitted') and j.get('oracle')==[1,1] and j.get('nop')==[0,0] and j.get('regrade')==[1] and j.get('probes',{}).get('touch')==0 and not j.get('probe_pass'));a=dict(task_hash=n+'|'+h,family=fam,ok=int(bool(score)),oracle=json.dumps(j.get('oracle')),nop=json.dumps(j.get('nop')),regrade=json.dumps(j.get('regrade')),touch=json.dumps(j.get('probes')),elapsed_seconds=round(j.get('seconds',0),1))
  old[n+'|'+h]=a
 header=['task_hash','family','ok','oracle','nop','regrade','touch','elapsed_seconds'];dump(af,header,([r[k] for k in header] for r in sorted(old.values(),key=lambda x:x['task_hash'])))
 audits=LOG/'specification-receipts.tsv';qold={(r['task'],r['hash'],r['reader']):r for r in loads(audits)};header=['task','hash','reader','decision']
 for dr in ['qa','confirm','spec2','audit2','portqa','crossqa','lateqa','probe','demorun','aged','scope']:
  for p in (R/dr).glob('*.json'):
   j=read(p);h=j.get('hash');ok=j.get('ok')
   if h and type(ok)==bool:qold[p.stem,h,dr]=dict(task=p.stem,hash=h,reader=dr,decision='pass' if ok else 'reject')
 for p in (R/'resolution').glob('*/*.json'):
  j=read(p);h=j.get('hash');dr=j.get('screen');dc=j.get('decision')
  if h and dr and dc:qold[p.parent.name,h,'challenge-'+dr]=dict(task=p.parent.name,hash=h,reader='challenge-'+dr,decision=dc)
 for p in (R/'lineage-review').glob('*/*.json'):
  j=read(p);h=j.get('hash');dr=j.get('prior_reader');ref=j.get('fully_refuted');n=p.parent.name
  if h and dr and type(ref)==bool:qold[n,h,'measured-'+dr]=dict(task=n,hash=h,reader='measured-'+dr,decision='fully_refuted' if ref else 'upheld_or_unresolved')
 for p in (R/'diagnostic-crosswalk').glob('*/*/review.json'):
  j=read(p);n=p.parent.parent.name;h=p.parent.name
  if j.get('verdict'):qold[n,h,'diagnostic-format']=dict(task=n,hash=h,reader='diagnostic-format',decision=j['verdict'])
 dump(audits,header,([r[k] for k in header] for _,r in sorted(qold.items())))
 sched=[];spec_fails=[];attempt={};by=defaultdict(Counter);ages=defaultdict(list);times=defaultdict(list);pan=read(R/'panel.json');pset={(v['n'],v['hash']) for v in pan.values()};panel=defaultdict(Counter);diagnoses=[]
 for key in (R/'studies').glob('s*/key.json'):
  try:
   epoch=int(key.parent.name[1:]);start=epoch/(1e9 if epoch>10**15 else 1e3)
  except:start=now
  for n,i in read(key).items():
   h=i['hash'];f=stmap.get(n,{}).get('fam','?');snap=key.parent/'tasks'/n;arm=f
   if f=='sqlvm':arm='sqlvm / '+('releng production report' if read(R/'work'/(stmap.get(n,{}).get('core',n)+'.info')).get('fam')=='releng' else 'initial reports')
   elif f=='archive':arm=f+' / '+('guide+C' if (snap/'environment/work/archive/released.c.gz').is_file() else 'binary+examples')+(' + extended corpus' if (snap/'tests/additional.py').is_file() else '')
   elif f in ('scan','synth'):arm=f+' / '+('public C derived oracle' if not (snap/'solution/equations.py').is_file() else 'initial model')
   elif f=='manual' and list((R/'manual-codefix'/n).glob('*/measured.json')) and h in {read(z).get('new_hash') for z in (R/'manual-codefix'/n).glob('*/measured.json')}:arm='manual / corrected oracle'
   for k in i.get('seeds',range(1,i['k']+1)):
    p=key.parent/'out/run'/f'{n}--seed-{k}';j=read(p/'result.json');ca=j.get('category','open');end=j.get('agent_exit','');state='S' if ca=='resolved' else 'F' if ca=='unresolved' and (end in ('Submitted','LimitsExceeded') or end=='RepeatedFormatError' and j.get('format_error_at_token_cap')) else ('U' if (R/'runner-health'/(key.parent.name+'.json')).is_file() else 'O') if ca=='open' else 'U'
    rec=snapmap.get((key.parent.name,n,k))
    if rec:ca=rec['category'];end=rec['agent_exit'] or '';state=rec['state'];j={'timings':{'agent_seconds':rec['agent_seconds']}}
    if ca=='open' and state=='U':ca='missing_no_live_controller'
    sec=j.get('timings',{}).get('agent_seconds');age=(now-start)/60;by[arm][state]+=1
    if sec is not None:times[arm].append(sec/60)
    elif state=='O':ages[arm].append(age)
    if (n,h) in pset:panel[f][state]+=1
    if state=='F':
     log=p/'verifier/test-output.txt';why=''
     if log.is_file():
      lines=[l.strip() for l in log.read_text(errors='replace').splitlines() if l.strip()];why=(lines[-1][:220] if lines else '')
     spec_fails.append([n,h[:12],k,f,why])
    attempt.setdefault((n,h),[]).append((k,state))
    sched.append([n,h,k,f,arm,i.get('route','default relay'),state,ca,end,round(sec,2) if sec is not None else '',round(age,1),str(key.parent.name)])
 dump(LOG/'rollout-receipts.tsv',['task','hash','seed','family','edition','placement','state','category','agent_exit','agent_seconds','age_since_launch_min','batch'],sorted(sched))
 base=[];pairs=duplicates()
 for n,st in stmap.items():
  p=R/'cand'/n;h=st.get('hash')
  if not h or not p.is_dir() or geth('adm',n,h).get('ok') is not True:continue
  if (R/'exclude.txt').exists() and n in (R/'exclude.txt').read_text().split():continue
  from author import deny
  if deny.search(n+' '+str(read(R/'work'/(n+'.info')).get('idea',''))):continue
  fam=st.get('fam');c=st.get('core',n);ran=int(hashlib.sha256(('receipt cutoff'+n+h).encode()).hexdigest()[:12],16)/(16**12)
  valid,_,_=qverdict(n,h);has=geth('probe',n,h).get('ok');bl=read(R/'blind'/n/(h+'.json')).get('state');d=branchscore(p,fam);bs=geth('rank',n,h)
  fan=Counter(x for _,x in attempt.get((n,h),[]));base.append(dict(n=n,h=h,core=pairs.get(c,c),easy=ran,proxy=2.6*(bl=='fail')-1.1*(bl=='pass')+d*.35+ran*.65,complexity=d+.09*min(17,bs.get('new_decision_edges_after_four',0))+ran*.75,accepted=valid,probe=has,attempt=fan))
 def unique(rows):
  seen=set();a=[]
  for r in rows:
   if r['core'] in seen:continue
   a.append(r);seen.add(r['core'])
   if len(a)>=400:break
  return a
 def selrow(tag,a):
  v=[x['accepted'] for x in a];z=sum([x['attempt'] for x in a],Counter())
  return [tag,len(a),v.count(True),v.count(False),v.count(None),sum(x['probe'] is False for x in a),ratio(z['S'],z['F']),z['O'],z['U']]
 keys={p.name:dg(p) for p in OUT.iterdir() if p.is_dir()};a=[r for r in base if keys.get(r['n'])==r['h']]
 fd=[]
 for n,h in sorted(keys.items()):
  sv=qverdict(n,h)[0];vr=[(r['reader'],r['decision']) for (nn,hh,dr),r in qold.items() if nn==n and hh==h]
  # Save only classification metadata, not generated instructions or private I/O.
  fd.append([n,h,sv,json.dumps(dict(sorted(vr)),sort_keys=True)])
 dump(LOG/'frozen-specification.tsv',['task','hash','integrated','individual_receipts'],fd)
 compare=[selrow('Stable random after mechanical admission',unique(sorted(base,key=lambda x:x['easy']))),selrow('Rank only by one-shot difficulty and source size',unique(sorted(base,key=lambda x:-x['proxy']))),selrow('Prefer executed branches and source complexity',unique(sorted(base,key=lambda x:-x['complexity']))),selrow('Require a positive current specification and no failed probe, then use complexity',unique(sorted([x for x in base if x['accepted'] and x['probe'] is not False],key=lambda x:-x['complexity']))),selrow('Actual integrated portfolio (current matching files)',a)]
 for p in (R/'failure-study').glob('*/*/*.json'):
  v=read(p);diagnoses.append([v.get('family'),v.get('state'),v.get('spec'),('solved (no failure to attribute)' if v.get('state')=='S' else v.get('cause'))])
 adjud=Counter(tuple(v[1:]) for v in diagnoses);qm=Counter(r['decision'] for r in qold.values() if r['reader']=='portqa');adok=sum(int(r['ok']) for r in old.values())
 docs=['# Evidence and selection ablations — '+date,f'{adok}/{len(old)} unique (name, content-hash) admission receipts passed. This includes superseded versions; the current-hash methods table is separate. Specification ledger has {len(qold)} hash/reader receipts (all retained when the ledger started plus newly observed versions; earlier superseded model decisions may be represented only in the time series).', '## Selecting from the same admitted population',table(['policy (diagnostic only)','folders','spec pass','spec reject','spec unknown','failed execution probe','Qwen solved/finished','open','other'],compare),'These are exact-version overlaps with separately scheduled trajectories, not randomized scores. Differences in sampling, missing reviews, and selective censoring prohibit causal comparisons. A blind failure can rank specification defects highly. The actual selector enforces negative-vote adjudication, native execution, versioned admission and core grouping.', '## Rollout editions',table(['task edition','Qwen solved/finished','open','other','median finished agent min','median launch age of open min'],[[k,ratio(v['S'],v['F']),v['O'],v['U'],round(statistics.median(times[k]),1) if times[k] else '—',round(statistics.median(ages[k]),1) if ages[k] else '—'] for k,v in sorted(by.items())]),'## Purposeful four-seed panel',f'{len(pset)} unique task versions nominated. Some nominations still lack all four launches or completions. Ranked placement headers affect only the upstream DP replica. The later durable cohort uses new unique seed numbers to replace launches without a surviving controller. Those missing-result launches are listed as other, never as finished failures.',table(['family','solved/finished','open','other'],[[k,ratio(v['S'],v['F']),v['O'],v['U']] for k,v in sorted(panel.items())]),'## Finished failures (actual verifier diagnostics)',table(['task','edition','seed','family','first reported failure'],[x[:-1]+[x[-1].replace('|','/')] for x in sorted(spec_fails)]),'## Post-outcome quality investigation','All finished failures and a deterministic one-in-seven subset of first-seed solves (when resources and independent reviews complete). First vs solved counts are not comparable without denominators and independent confirmation.',table(['official','spec assessment','attribution','reviews'],[[*k,v] for k,v in sorted(adjud.items())])]
 (LOG/'EVIDENCE.tmp').write_text('\n\n'.join(docs)+'\n');(LOG/'EVIDENCE.tmp').replace(LOG/'EVIDENCE.md');print(date,len(old),len(qold),len(sched),len(base),flush=True)
if __name__=='__main__':
 while True:
  try:write_ledger()
  except Exception as e:
   import traceback;print(traceback.format_exc()[-600:],flush=True)
  if 'loop' not in sys.argv:break
  time.sleep(95)
