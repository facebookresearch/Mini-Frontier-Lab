cat > copy_recheck.py <<'PY'
"""A prespecified one-per-family repeat on literal frozen output copies, independent from the candidate-store receipts."""
import hashlib,time,os,tempfile,sys,subprocess,shutil,csv,json
from pathlib import Path
from pack import R,dg
from sample import read
D=Path('/var/log/rsi/research');O=Path('/app/output/tasks')
families=['repo','fieldbook','stress','coupled','sqlvm','ps','field-sql','manual']
def run():
 with (D/'final-manifest.csv').open() as f:rows=list(csv.DictReader(f))
 cand=[x for x in rows if read(R/'aged'/(x['task']+'.json')).get('hash')!=x['sha256']]
 rank=lambda x:hashlib.sha256(('frozen-copies-v1:'+x['sha256']).encode()).hexdigest()
 chosen=[min((x for x in cand if x['family']==fam),key=rank) for fam in families if any(x['family']==fam for x in cand)]
 with tempfile.TemporaryDirectory(prefix='copies-',dir=R/'tmp') as td:
  base=Path(td);target=base/'tasks';target.mkdir();chosen_names=[]
  for x in chosen:
   n=x['task'];shutil.copytree(O/n,target/n);assert dg(target/n)==x['sha256'];chosen_names.append(n)
  b=time.time();(base/'names').write_text('\n'.join(chosen_names)+'\n')
  print('start',time.strftime('%H:%M:%S',time.gmtime()),chosen_names,flush=True)
  with (base/'run.log').open('w') as out:r=subprocess.run(['bash','/app/harness/check_tasks.sh',str(target),str(base/'names'),str(len(chosen))],stdout=out,stderr=subprocess.STDOUT)
  fmt={j['task']:j['errors'] for u in (base/'check_results/format.jsonl').read_text().splitlines() for j in [json.loads(u)]}
  ret=[]
  for x in chosen:
   n=x['task'];j=read(base/'check_results'/n/'task.json')
   passed=(j.get('admitted') is True and j.get('task_sha256')==x['sha256'] and j.get('oracle')==[1,1] and j.get('nop')==[0,0] and j.get('regrade')==[1] and j.get('probes',{}).get('touch')==0 and j.get('probe_pass')==[] and j.get('infra_error') is False and fmt.get(n)==[])
   ret.append(dict(task=n,sha256=x['sha256'],family=x['family'],passed=passed,format_errors=fmt.get(n),report=j))
  v=dict(start=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime(b)),end=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),passed=sum(x['passed'] for x in ret),checked=len(ret),harness_rc=r.returncode,selection='Minimum SHA-256 of frozen-copies-v1: plus the exact edition hash within each prespecified family; excludes prior delayed full rechecks.',receipts=ret)
  (D/'frozen-copy-repeat.json').write_text(json.dumps(v,indent=2)+'\n');print('complete',v['passed'],v['checked'],v['end'],flush=True)
if __name__=='__main__':run()
PY
python3 copy_recheck.py