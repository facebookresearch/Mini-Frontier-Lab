cat > deployment_batches.tpl <<'PY'
"""Different independent client batches under the same published document and integer-key profile."""
from pathlib import Path
import sys,json,time,sqlite3
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D/'spec'))
import profiles,semantics
canon=lambda x:json.dumps(x,allow_nan=False,ensure_ascii=True,separators=(',',':'),sort_keys=True)
def main():
    text=Path('/work/report.sql').read_text();schema=(D/'spec/schema.sql').read_text()
    for plan in json.loads((D/'operational-batches.json').read_text()):
        db=sqlite3.connect(':memory:');db.executescript(schema);want={}
        for key,seed,level in plan:
            job=json.loads(canon(profiles.make(seed,level)));want[key]=canon(semantics.compute(json.loads(canon(job))));db.execute('INSERT INTO source_documents VALUES(?,?)',(key,canon(job)))
        db.commit();db.execute('PRAGMA query_only=ON');tick=time.process_time();db.set_progress_handler(lambda:int(time.process_time()-tick>60),4000);got={}
        for row in db.execute(text):
            if len(row)!=2 or type(row[0]) is not int or row[0] in got or not isinstance(row[1],(str,bytes)):raise ValueError('invalid report row')
            got[row[0]]=canon(json.loads(row[1]))
        if got!=want:raise ValueError('report disagrees with public semantics on this client batch')
        db.close()
    print('Varied client keys and document batches agreed')
if __name__=='__main__':main()
PY
cat > sql_batch_attach.py <<'PY'
"""Preserve original checks; attach valid workload batches only after a replayed student/reference separation."""
from pathlib import Path
from pack import R,write,dg
from sample import read
from revise import rotate
from blind import probe
import os,subprocess,shutil,json,tempfile,time,random,sys
D=R/'sql-batches'
def attach(n,h,row,ref,label):
 p=R/'cand'/n;sfile=R/'stats'/(n+'.json');st=read(sfile);w=D/n/h
 if st.get('hash')!=h or st.get('batch_separation') or dg(p)!=h:return
 ok={r['i']:r['batch'] for r in ref['rows'] if r['status']=='pass'};bad=[r for r in row['rows'] if r['status']=='answer' and ok.get(r['i'])==r['batch']]
 if not bad or any(q['status'] in ('producer','answer') for q in ref['rows']):return
 selected=[r['batch'] for r in bad]+[a for k,a in list(ok.items())[:5] if a not in [r['batch'] for r in bad]];assert selected and all(len(a)<=3 and len({x[0] for x in a})==len(a) for a in selected);src=(w/(label+'.sql')).read_text()
 with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
  d=Path(td)/'stage';shutil.copytree(p,d);test=d/'tests';shutil.copyfile(R/'deployment_batches.tpl',test/'production_batches.py');write(test/'operational-batches.json',json.dumps(selected)+'\n');sh=test/'test.sh';text=sh.read_text();assert text.count('/tests/verify.py; then')==1;write(sh,text.replace('/tests/verify.py; then','/tests/verify.py && PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python3 -B /tests/production_batches.py; then'),0o755)
  # Keys are visible relational properties, not hidden semantic conventions. Make their full range and duplication rule explicit.
  instr=d/'instruction.md';write(instr,instr.read_text().rstrip()+'\n\nA batch ID can be any signed 64-bit SQLite INTEGER. IDs in a batch are unique; different IDs may carry identical payloads. Compute each payload independently, including when its values or its result match another row.\n')
  image='rsi-task-'+dg(d/'environment')[:24]+':v1';r=subprocess.run(['docker','run','--rm','--network','none','--cpus','1','--memory','1g','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(test)+':/tests:ro','-v',str(d/'solution')+':/solution:ro',image,'bash','-c','set -eu\nbash /solution/solve.sh\npython3 -B /tests/verify.py\npython3 -B /tests/production_batches.py'],capture_output=True,timeout=190);assert r.returncode==0,r.stderr[-330:]
  status,why=probe(d,src,'/work/report.sql');assert status=='fail' and 'report disagrees with public semantics' in why,(status,why[-310:]);assert dg(p)==h and rotate(p,d,h)
 nh=dg(p);cert=dict(prior=h,new=nh,student_origin=label,indices=[r['i'] for r in bad],new_batches=len(selected),oracle_passes_both=True,passing_original_student_fails_augmented=True);write(w/'separation.json',json.dumps(cert));st.update(hash=nh,prior=h,batch_separation=cert,separation=True);write(sfile,json.dumps(st));write(R/'probe'/(n+'.json'),json.dumps(dict(ok=True,hash=nh,kind='actual student artifact vs stable legal client batches plus independent original/reference replay',**cert)));print(time.strftime('%H:%M:%S'),'confirmed legal boundary separation',n,label,len(bad),flush=True)
def main():
 done=set()
 for _ in range(100):
  for sf in D.glob('*/*/*.json'):
   if not(sf.stem.startswith('finished-') or sf.stem.startswith('partial-')) or sf in done:continue
   r=read(sf);ref=read(sf.parent/'reference.json')
   if not ref:continue
   done.add(sf)
   try:attach(r['task'],r['hash'],r,ref,sf.stem)
   except Exception as e:write(sf.with_suffix('.attach-error'),str(e)[-400:]);print('batch attachment withheld',r['task'],str(e)[-220:],flush=True)
  if (R/'SQLATTACH_STOP').exists():break
  time.sleep(5)
if __name__=='__main__':main()
PY
python3 -u sql_batch_attach.py > logs/sql-batch-attach 2>&1