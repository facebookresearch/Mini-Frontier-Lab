"""Distinguish reusing a source-to-SQL compiler from reusing the concrete deployed SQL report."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,sys,os,subprocess,tempfile
from sample import read
from pack import R,write,dg
from blind import probe
D=R/'artifact-transfer';D.mkdir(exist_ok=True)
def try_one(rec):
 n=rec['donor'];m=rec['recipient'];a=R/'cand'/n;b=R/'cand'/m;f=D/(n+'--'+m+'.json')
 try:
  d=R/'sqlvm'/n/'report.sql';assert d.is_file()
  # Materialize independently from the donor's actual reference in its own image.
  with tempfile.TemporaryDirectory(dir=R/'tmp') as t:
   cmd=['docker','run','--rm','--network','none','--cpus','1','--memory','1g','-v',str(a/'solution')+':/solution:ro','-v',t+':/export:rw','rsi-task-'+dg(a/'environment')[:24]+':v1','bash','-c','set -eu\nbash /solution/solve.sh\ncp /work/report.sql /export/report.sql']
   z=subprocess.run(cmd,capture_output=True,timeout=30);assert z.returncode==0;code=(Path(t)/'report.sql').read_text()
  state,why=probe(b,code,'/work/report.sql')
  write(f,json.dumps(dict(donor=n,recipient=m,hash=dg(b),compiler_reward=rec['passed'],artifact_replay=state,message=why[-350:])))
 except Exception as e:write(f,json.dumps(dict(donor=n,recipient=m,state='unavailable',error=str(e)[-260:])))
if __name__=='__main__':
 rows=[read(q) for q in (R/'transfer').glob('*.json')];rows=[v for v in rows if v.get('group')=='sqlvm' and 'passed' in v]
 with ThreadPoolExecutor(4) as ex:list(ex.map(try_one,rows))
