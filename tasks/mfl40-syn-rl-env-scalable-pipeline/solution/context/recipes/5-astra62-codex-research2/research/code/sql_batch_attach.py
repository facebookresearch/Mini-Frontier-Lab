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
