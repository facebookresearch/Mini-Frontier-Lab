python3 - <<'PY'
from pathlib import Path as P
p=P('select_rules.py');s=p.read_text().replace("'repo':.66,","'repo':.70,'fieldbook':.77,").replace("('archive','repo')","('archive','repo','fieldbook')").replace("'ps','jq','repo')","'ps','jq','repo','fieldbook')").replace("if st.get('archive_docs'):odds+=.13","if st.get('archive_docs'):odds+=.13\n  if fam=='fieldbook' and st.get('changed_records',0)>=2:odds+=.14");p.write_text(s)
p=P('crossqa.py');s=p.read_text().replace("('repo','archive')","('repo','archive','fieldbook')").replace("('repo','campaign-long','archive','stress')","('repo','campaign-long','archive','fieldbook','stress')");p.write_text(s)
p=P('microcohort.py');s=p.read_text().replace("'campaign-long':4","'campaign-long':4,'fieldbook':3").replace("('campaign-long','campaign','stress','repo')","('campaign-long','campaign','stress','repo','fieldbook')");p.write_text(s)
p=P('evidence_ledger.py');s=p.read_text().replace("'audit2','portqa','demorun'","'audit2','portqa','crossqa','demorun'");p.write_text(s)
p=P('audit_v2.py');s=p.read_text().replace("family=='archive'","family in ('archive','fieldbook','repo')").replace("'archive':8,","'fieldbook':9,'repo':12,'campaign-long':11,'archive':8,");p.write_text(s)
p=P('final_report.py');s=p.read_text().replace("'audit2','portqa','demorun'","'audit2','portqa','crossqa','demorun','aged'").replace("'blind','near','rank'","'blind','near','near2','rank'").replace("elif dr=='near':","elif dr in ('near','near2'):");s=s.replace("for k,v in extra.items():doc.append",'''extra.update({
 'New-version maintenance repo': ('completed feature programs',len(list((R/'repo-drafts').glob('*/increment.py'))),'independent field case programs',len(list((R/'repo-drafts').glob('*/cases.py'))),'packaged',rows['repo']['pack']),
 'Extended operating shifts': ('baseline studies',len(list((R/'long-campaign').glob('*/exploration.json'))),'withheld or failed constructions',len(list((R/'long-campaign').glob('*/error'))),'packaged',rows['campaign-long']['pack']),
 'Public-C-derived calibration and scan': ('completed source/native certificates',len(list((R/'from-c').glob('*/evidence.json'))),'unsuccessful conversion observations',len(list((R/'from-c').glob('*/err-*')))),
 'Operational workflow recovery': ('acceptable fixed-input corpora',len(list((R/'field-repair').glob('*/metric.json'))),'stored rejections',len(list((R/'field-repair').glob('*/error')))),
 'Measured fieldbook': ('archive guide construction attempts',len(list((R/'fieldbook').glob('*/'))),'packages',rows['fieldbook']['pack'],'withheld attempts',len(list((R/'fieldbook').glob('*/err-*')))),
 'Independent SQL recovery': ('source/query parent attempts',len(list((R/'sql-recovery').glob('*/'))),'native SQL author outputs',len(list((R/'sql-recovery').glob('*/*.sql'))),'stored error observations',len(list((R/'sql-recovery').glob('*/*.error'))))})
 for k,v in extra.items():doc.append''')
p.write_text(s)
PY
cat >qa_challenge_plus.py <<'PY'
from concurrent.futures import ThreadPoolExecutor
from pack import R
from sample import read
from resolve_v2 import second,patch,D
import time,sys,random
def main():
 pending={};seen=set();rng=random.Random(2005)
 with ThreadPoolExecutor(20) as ex:
  while not (R/'CROSSQA_STOP').exists():
   pending={k:v for k,v in pending.items() if not v.done()};opts=[]
   for f in (R/'crossqa').glob('*.json'):
    n=f.stem;q=read(f);h=q.get('hash');st=read(R/'stats'/f.name);w=D/n
    if not h or q.get('ok') is not False or st.get('hash')!=h:continue
    j=read(w/(h+'-crossqa.json'));kind=''
    if not j:kind='check'
    elif j.get('decision')=='prose' and not (w/(h+'-patch.json')).is_file():kind='fix'
    k=n,h,kind
    if not kind or k in seen or k in pending:continue
    opts.append((rng.random()+(kind=='check'),k,j))
   for _,k,j in sorted(opts,reverse=True)[:max(0,20-len(pending))]:
    seen.add(k);n,h,kind=k;pending[k]=ex.submit(second,n,h,'crossqa') if kind=='check' else ex.submit(patch,n,h,[j])
   time.sleep(6)
if __name__=='__main__':main()
PY
cat >save_code.py <<'PY'
"""Copy only authoring, validation and curation code, templates and prompts to the research bundle."""
from pathlib import Path
import shutil
R=Path('/tmp/lab');out=Path('/var/log/rsi/research/code');out.mkdir(parents=True,exist_ok=True)
files=set(R.glob('*.py'))|set(R.glob('*.tpl'))|set(R.glob('build-*/Dockerfile'))|set((R/'prompts').glob('*'))|{R/'rpc-wrap',R/'scheduler.json',R/'native-env.Dockerfile'}
files.update(R/'manual'/fn for fn in ['api.py','package.py','capture.py','capture_extra.py','sections.py','driver.tpl','cli_prompt_hard'])
for p in files:
 if p.is_file():
  t=out/p.relative_to(R);t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,t)
print('Saved',len([p for p in out.rglob('*') if p.is_file()]),'pipeline-code and prompt files')
PY
python3 save_code.py
python3 -m py_compile final_report.py evidence_ledger.py crossqa.py qa_challenge_plus.py select_rules.py microcohort.py
python3 -u qa_challenge_plus.py >logs/crossqa-challenge 2>&1