from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,json,subprocess,time,sys,tempfile,random,shutil
from pack import R
from sample import read
def one(p,st):
 nm=p.name;h=st['hash'];fam=st['fam']
 if fam not in ('xslt','ps','opt','inv','codec','fast','sql','rpc','compile','jq'):return
 try:
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='probe-') as t:
   td=Path(t);prog=(p/'solution/solve.sh').read_text().split("<<'REFERENCE_END'\n",1)[1].split('\nREFERENCE_END\n',1)[0]
   answer={'sql':'report.sql','ps':'filter.ps','xslt':'transform.xsl','jq':'filter.jq'}.get(fam,'answer.py');(td/answer).write_text(prog)
   image={'xslt':'lab-xslt','ps':'lab-ps','opt':'lab-math','jq':'lab-jq'}.get(fam,'python:3.12-slim-bookworm')
   work=p/'environment/work';cmd=['docker','run','--rm','--name','lp-'+nm[:60]+'-'+os.urandom(3).hex(),'--read-only','--network','none','--pids-limit','100','--cpus','1.2','--memory','2g','--tmpfs','/tmp:rw,exec,mode=1777,size=250m','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=17','-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=1','-e','FAMILY='+fam,'-e','FUZZ_SEED='+str(int(h[:12],16)),'-v',f'{work}:/public:ro','-v',f'{td}:/tmp-ref:ro','-v',f'{p}/tests:/testing:ro','-v',f'{R}/fuzz-in.py:/fuzz.py:ro']
   if fam in ('ps','xslt','rpc','compile','jq'):
    pub=td/'work';shutil.copytree(work,pub);shutil.copyfile(td/answer,pub/({'rpc':'client.py','compile':'compile.py'}.get(fam,answer)));pub.chmod(0o755)
    cmd+=['-v',f'{pub}:/work:ro']
   proc=subprocess.run(cmd+[image,'python3','-B','/fuzz.py'],capture_output=True,timeout=140)
   try:rec=json.loads(proc.stdout.decode().strip().splitlines()[-1]);assert isinstance(rec,dict) and 'ok' in rec
   except Exception:raise ValueError(proc.stderr.decode(errors='replace')[-1200:])
  rec.update(hash=h);t=R/'probe'/(nm+'.tmp');t.write_text(json.dumps(rec));t.replace(t.with_suffix('.json'))
  print(time.strftime('%H:%M:%S'),nm,rec['ok'],str(rec['issues'])[:240],rec.get('baseline'),flush=True)
 except Exception as e:print('probe issue',nm,str(e)[:330],flush=True)
def main():
 seen=set();pending={};rng=random.Random(841)
 with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 10) as ex:
  while not (R/'PROBE_STOP').exists():
   pending={k:v for k,v in pending.items() if not v.done()}
   opts=[]
   for f in (R/'stats').glob('*.json'):
    st=read(f);nm=f.stem;h=st.get('hash')
    if not h or (nm,h) in seen or read(R/'probe'/f.name).get('hash')==h:continue
    opts.append((rng.random()+(0.1 if st['fam'] in ('sql','inv','opt') else 0),nm,st))
   opts.sort(reverse=True)
   for _,nm,st in opts[:max(0,ex._max_workers-len(pending))]:
    seen.add((nm,st['hash']));pending[nm]=ex.submit(one,R/'cand'/nm,st)
   time.sleep(2.0)
if __name__=='__main__':main()
