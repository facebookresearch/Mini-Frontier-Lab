"""Report separately authoring, current-hash gates, all sampled versions and exact delivered versions."""
from pathlib import Path
from collections import Counter,defaultdict
import json,time,csv,statistics,re,os,sys
from sample import stats,read
from pack import R,dg
from select_rules import qverdict,geth,duplicates
LOG=Path('/var/log/rsi/research');OUT=Path('/app/output/tasks')
def ratio(yes,no):return f'{yes}/{yes+no}'
def table(header,rows):return '\n'.join(['| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|',*['| '+' | '.join(map(str,r))+' |' for r in rows]])
def version_arm(f,st,p):
 if f=='archive':
  cm=st.get('source_method') or 'full-ticket'
  if p and p.is_dir():
   source='guide+C' if (p/'environment/work/archive/released.c.gz').is_file() else 'binary+examples'
   if (p/'tests/additional.py').is_file():source+=' + second corpus'
  else:source='unknown revision'
  return cm+' • '+source
 return ''
def make():
 now=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime());rows=defaultdict(Counter);selected=defaultdict(Counter);selected_q=Counter();experimental=defaultdict(Counter);proxy=defaultdict(Counter);hy={};stmap={};outfiles={};names={}
 for f in (R/'work').glob('*.info'):
  v=read(f);names[f.stem]=v.get('fam','?')
 for f in (R/'stats').glob('*.json'):
  st=read(f);n=f.stem;family=st.get('fam','?');names[n]=family;stmap[n]=st
 for n,fam in names.items():
  if fam in ('archive-draft',):continue
  raw=(R/'raw'/(n+'.txt')).is_file() or (R/'manual/raw'/(n+'.txt')).is_file();st=stmap.get(n,{})
  if raw or st:rows[fam]['draft']+=1
 # Derived candidates sometimes fail before receiving package metadata. Count unique started parents as written candidates only when their requisite generated source/fixture exists, separately below.
 for n,st in stmap.items():
  f=st.get('fam','?');h=st.get('hash');p=R/'cand'/n
  if not h or not p.is_dir():continue
  row=rows[f];row['pack']+=1;a=geth('adm',n,h);pr=geth('probe',n,h);q,g,g2=qverdict(n,h)
  ad=a.get('ok');px=pr.get('ok')
  if type(ad)==bool:row['A'+str(int(ad))]+=1
  if type(q)==bool:row['Q'+str(int(q))]+=1
  if type(px)==bool:row['P'+str(int(px))]+=1
  if q is True and ad is True:row['AQ']+=1
  if q is True and ad is True and px is True:row['AQP']+=1
  if f=='archive':
   arm=version_arm(f,st,p);e=experimental[arm];e.update(pack=1,A1=int(ad is True),A0=int(ad is False),Q1=int(q is True),Q0=int(q is False))
 keys={};runs=defaultdict(list)
 for kf in (R/'studies').glob('s*/key.json'):
  for n,info in read(kf).items():
   h=info['hash'];keys[n,h]=kf.parent/'tasks'/n
 res=stats();dupk=0
 for (n,h),vs in res.items():
  fam=names.get(n,'?');row=rows[fam];v=Counter(s for k,s in vs);row.update(v);row['versions']+=1;dupk+=len(vs)-len(set(k for k,s in vs));row['atleast2F']+=v['F']>=2
  if fam=='archive':
   label=version_arm(fam,stmap.get(n,{}),keys.get((n,h)));experimental[label].update(v)
  b=read(R/'blind'/n/(h+'.json')).get('state','not run')
  proxy[(fam,b)].update(v)
 for p in sorted(OUT.glob('*')):
  if not p.is_dir():continue
  n=p.name;h=dg(p);st=stmap.get(n,{});fam=names.get(n,'?');outfiles[n]=h
  a=geth('adm',n,h);v=geth('probe',n,h);q,q1,q2=qverdict(n,h);S=Counter(s for k,s in res.get((n,h),[]));selected_q.update(S);selected_q['sampled']+=bool(S);selected_q['finished_versions']+=bool(S['S']+S['F']);selected_q['twoF']+=S['F']>=2;selected_q['threeS']+=S['S']>=3
  e=selected[fam];e.update(out=1,A1=int(a.get('ok') is True),Q1=int(q is True),Q0=int(q is False),P1=int(v.get('ok') is True),match=int(st.get('hash')==h));e.update(S);rows[fam]['out']+=1
  if fam=='archive':experimental[version_arm(fam,st,p)]['out']+=1
  hy[n]=[n,h,fam,st.get('core',n),a.get('ok'),q,v.get('ok'),S['S'],S['F'],S['O'],S['U'],st.get('archive_docs',False),st.get('extended',0)]
 metric=lambda rr,k:ratio(rr[k+'1'],rr[k+'0'])
 def line(k,r):return [k,r['draft'],r['pack'],metric(r,'A'),metric(r,'Q'),metric(r,'P'),r['AQ'],ratio(r['S'],r['F']),r['O'],r['U'],r['out']]
 total=sum((Counter(r) for r in rows.values()),Counter())
 doc=[f'# Internal measurements — {now}',"These are measured local results, not external grades. Current-version gates use exact package hashes. Completed author responses and distinct derived packaged candidates are in the written column; construction attempts that never reached a package are counted separately for derived arms. Qwen uses all sampled hashes in the first table, with other and open outcomes kept separate. Sampling is purposeful, not random; a finished-only solve rate is heavily biased toward quick tasks while other attempts are still running.",table(['author / task family','written','packaged','admission pass/checked','integrated spec pass/checked','execution probe pass/checked','admitted + spec pass','Qwen solved/finished','open','other','selected'],[line(k,r) for k,r in sorted(rows.items())]+[line('TOTAL',total)]),'## Construction experiments']
 extra={
 'Legacy source assembly (salvaged and separately authored)': ('complete program modules',len(list((R/'legacy_write').glob('*/program.py'))),'case modules',len(list((R/'legacy_write').glob('*/cases.py'))),'harvested intermediate projects',len(list((R/'legacy_parents').iterdir()))),
 'Archive differential': ('native compile attempts',len([p for p in (R/'archive').iterdir() if p.is_dir()]),'built ELF files',len(list((R/'archive').glob('*/archive.native'))),'guide + C at current hash',sum(bool(x.get('archive_docs')) for x in stmap.values() if x.get('fam')=='archive')),
 'Independent extended workflows': ('written case modules',len(list((R/'additional').glob('*/additional.py'))),'accepted extensions',sum(bool(x.get('extended')) for x in stmap.values() if x.get('fam')=='archive'),'rejected attachment attempts',len(list((R/'additional').glob('*/error-*')))),
 'CPU-calibrated scale': ('written workloads',len(list((R/'stress').glob('*/workload.py'))),'optimized rewrites',len(list((R/'stress').glob('*/optimized.py'))),'accepted timing certificates',len(list((R/'stress').glob('*/*.cert')))),
 'SQLVM': ('compile candidates attempted',len([p for p in (R/'sqlvm').iterdir() if p.is_dir()]),'query built',len(list((R/'sqlvm').glob('*/report.sql'))),'packaged',rows['sqlvm']['pack']),
 'Native synthesis': ('source drafts',rows['synth']['draft'],'started pack',len([p for p in (R/'synth').iterdir() if p.is_dir()]),'packaged',rows['synth']['pack']),
 'Campaign planning': ('source drafts',rows['campaign']['draft'],'started pack',len([p for p in (R/'campaign').iterdir() if p.is_dir()]),'packaged',rows['campaign']['pack']),
 'Binary migration': ('parent projects with at least one side started',len([p for p in (R/'bridge').iterdir() if p.is_dir()]),'both interfaces implemented',sum((p/'source.inverse.py').is_file() and (p/'target.inverse.py').is_file() for p in (R/'bridge').iterdir()),'packaged',rows['bridge']['pack'])}
 extra.update({
 'New-version maintenance repo': ('completed feature programs',len(list((R/'repo-drafts').glob('*/increment.py'))),'independent field case programs',len(list((R/'repo-drafts').glob('*/cases.py'))),'packaged',rows['repo']['pack']),
 'Extended operating shifts': ('baseline studies',len(list((R/'long-campaign').glob('*/exploration.json'))),'withheld or failed constructions',len(list((R/'long-campaign').glob('*/error'))),'packaged',rows['campaign-long']['pack']),
 'Public-C-derived calibration and scan': ('completed source/native certificates',len(list((R/'from-c').glob('*/evidence.json'))),'unsuccessful conversion observations',len(list((R/'from-c').glob('*/err-*')))),
 'Operational workflow recovery': ('acceptable fixed-input corpora',len(list((R/'field-repair').glob('*/metric.json'))),'stored rejections',len(list((R/'field-repair').glob('*/error')))),
 'Measured fieldbook': ('archive guide construction attempts',len(list((R/'fieldbook').glob('*/'))),'packages',rows['fieldbook']['pack'],'withheld attempts',len(list((R/'fieldbook').glob('*/err-*')))),
 'Independent SQL recovery': ('source/query parent attempts',len(list((R/'sql-recovery').glob('*/'))),'native SQL author outputs',len(list((R/'sql-recovery').glob('*/*.sql'))),'stored error observations',len(list((R/'sql-recovery').glob('*/*.error'))))})
 for k,v in extra.items():doc.append('- '+k+': '+', '.join(f'{v[i+1]} {v[i]}' for i in range(0,len(v),2))+'.')
 doc+=['## Archive ablations', 'Source-first cases, rescued functional programs from rejected tickets, and passing full-ticket parents are distinguished. Each native/C/extended edition is a distinct hash. Current gates/selection describe current editions; Qwen includes older snapshots classified from their actual files.',table(['source method and public material','current packages','admit pass/checked','spec pass/checked','all-version Qwen solved/finished','open','other','selected'],[[k,r['pack'],metric(r,'A'),metric(r,'Q'),ratio(r['S'],r['F']),r['O'],r['U'],r['out']] for k,r in sorted(experimental.items())]),'## Exact delivered versions',table(['family','selected','exact admit','spec pass','spec reject','execution probe pass','Qwen solved/finished','open','other'],[[k,r['out'],r['A1'],r['Q1'],r['Q0'],r['P1'],ratio(r['S'],r['F']),r['O'],r['U']] for k,r in sorted(selected.items())])]
 ds=sum((Counter(q) for q in selected.values()),Counter());doc.append(f'{len(hy)} folders; {ds["A1"]} have a matching official admission, {ds["Q1"]} a positive integrated specification review, {ds["Q0"]} a matching negative review, and {ds["P1"]} a successful execution-probe receipt. {selected_q["sampled"]} final versions sampled; {selected_q["finished_versions"]} with at least one finished attempt. Qwen: {ds["S"]} solved, {ds["F"]} finished failures, {ds["O"]} open, {ds["U"]} other. {selected_q["twoF"]} final versions already have two completed failures; {selected_q["threeS"]} have at least three solves. {dupk} duplicated (task,hash,seed) entries among all local launches.')
 btot=defaultdict(Counter)
 for (fam,b),v in proxy.items():
  if b in ('fail','pass'):btot[(b,'archive' if fam=='archive' else 'others')].update(v)
 doc+=['## Proxy and audit checks','Blind means one independent DeepSeek response, replayed in the task image. It is not an official attempt and cannot interact with an archived utility. Matched against Qwen only for the same exact task hashes:',table(['one-shot result','family','Qwen solved/finished','open','other'],[[b,g,ratio(v['S'],v['F']),v['O'],v['U']] for (b,g),v in sorted(btot.items())])]
 for dr in ('qa','confirm','spec2','audit2','portqa','crossqa','demorun','aged','resolution','blind','near','near2','nearq','rank'):
  files=(R/dr).glob('*/*.json') if dr in ('resolution','blind') else (R/dr).glob('*.json')
  j=[read(x) for x in files]
  if dr in ('qa','confirm','spec2','audit2','portqa','crossqa','demorun','aged'): counts=Counter('pass' if v['ok'] else 'reject' for v in j if 'ok'in v)
  elif dr=='resolution':counts=Counter(v.get('decision','?') for v in j)
  elif dr in ('near','near2','nearq'):counts=Counter('same core' if v.get('same') else 'distinct' for v in j)
  elif dr=='blind':counts=Counter(v.get('state','?') for v in j)
  else:counts=Counter({'real branch-coverage records':len(j)})
  doc.append('- '+dr+': '+', '.join(f'{z} {k}' for k,z in sorted(counts.items()))+'.')
 orig=[read(f) for f in (R/'learner').glob('*/*/*/original.json')];gen=[read(f) for f in (R/'learner').glob('*/*/*/generalize.json')];sep=sum(bool(s.get('separation')) for s in stmap.values())
 doc.append(f'- Learner differential: {sum(bool(j.get("pass_original")) for j in orig)}/{len(orig)} extractable implementations replayed the original verifier; {sum(bool(j.get("tested")) for j in gen)} have usable fresh-input trials; {sep} current programs received a validated learner-separating input.')
 tmp=LOG/'FINAL-MEASUREMENTS.tmp';tmp.write_text('\n\n'.join(doc)+'\n');tmp.replace(LOG/'FINAL-MEASUREMENTS.md')
 with (LOG/'manifest.tmp').open('w') as f:
  w=csv.writer(f);w.writerow(['task','sha256','family','core','admitted','integrated_spec','execution_probe','qwen_solved','qwen_finished_failures','qwen_open','qwen_other','complete_c_and_guide','added_distinct_workflows']);w.writerows(hy.values())
 (LOG/'manifest.tmp').replace(LOG/'final-manifest.csv')
 print(now,len(hy),ds,dict(total),flush=True)
if __name__=='__main__':
 while True:
  try:make()
  except Exception as e:print('measurement issue',repr(e),flush=True)
  if 'loop' not in sys.argv:break
  time.sleep(85)
