from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,os,json,hashlib,sys,re,random,subprocess,tempfile
from pack import R,write,dg
from sample import read
D=R/'coverage';D.mkdir(exist_ok=True)
def run(n,st,p,source,mode,key):
 f=D/(key+'.json')
 try:
  if not f.exists():
   test=p/'tests';refs=test/'spec';img='rsi-task-'+dg(p/'environment')[:24]+':v1';cid='branch-'+os.urandom(5).hex()
   with tempfile.TemporaryDirectory(dir=R/'tmp') as tmp:
    t=Path(tmp);t.chmod(0o755);write(t/'impl.py',source)
    cmd=['docker','run','--rm','--name',cid,'--network','none','--read-only','--memory','1100m','--cpus','1','--pids-limit','64','--tmpfs','/tmp:rw,exec,mode=1777,size=140m','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=0','-e','MODE='+mode,'-e','MAX_LEVEL='+str(st.get('level',4)),'-e','CLI_NAME=/usr/local/bin/'+st.get('core',n),'-v',str(test)+':/tests:ro','-v',str(t)+':/ref:ro','-v',str(R/'branch_child.py')+':/child.py:ro','-v',str(R/'branch_in.py')+':/measure.py:ro']
    if refs.is_dir():cmd+=['-v',str(refs)+':/refs:ro']
    r=subprocess.run(cmd+[img,'python3','-B','/measure.py'],capture_output=True,timeout=63)
    if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-400:])
    result=json.loads(r.stdout.decode().splitlines()[-1])
   result['kind']=mode;write(f,json.dumps(result))
  j=read(f);j.update(hash=st['hash'],program_digest=key);write(R/'rank'/(n+'.json'),json.dumps(j))
 except Exception as e:write(D/(n+'.err'),str(e)[:450])
def main():
 pend={};seen=set();rng=random.Random(1991)
 with ThreadPoolExecutor(6) as ex:
  while not (R/'COVERAGE_STOP').exists():
   pend={k:f for k,f in pend.items() if not f.done()};opts=[]
   for f in (R/'stats').glob('*.json'):
    n=f.stem;st=read(f);fam=st.get('fam');h=st.get('hash');p=R/'cand'/n
    if fam not in ('archive','manual','sqlvm','ps','jq','repo') or not p.is_dir() or (n,h) in seen or n in pend or read(R/'rank'/f.name).get('hash')==h or not read(R/'adm'/f.name).get('ok'):continue
    if fam in ('archive','repo'):src=(p/'solution/portable.py').read_text()
    elif fam=='manual':
     try:src=(p/'solution/solve.sh').read_text().split("<<'RSI_PROGRAM_EOF'\n")[1].split('\nRSI_PROGRAM_EOF')[0]
     except:continue
    else:src=(p/'environment/work/semantics.py').read_text()
    mode='cli' if fam in ('archive','manual','repo') else 'function'
    tc=p/'tests/cases.py' if mode=='cli' else p/'tests/spec/profiles.py'
    key=hashlib.sha256(src.encode()+tc.read_bytes()+(str(st.get('extended',0))+str(st.get('level',4))).encode()).hexdigest()
    opts.append((rng.random()+1*(fam in ('archive','sqlvm')),n,st,p,src,mode,key))
   opts.sort(reverse=True)
   for _,n,st,p,s,m,key in opts[:max(0,6-len(pend))]:seen.add((n,st['hash']));pend[n]=ex.submit(run,n,st,p,s,m,key)
   time.sleep(3)
if __name__=='__main__':main()
