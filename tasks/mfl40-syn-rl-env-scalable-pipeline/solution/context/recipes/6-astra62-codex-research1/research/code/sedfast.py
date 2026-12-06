"""Install the streaming-buffer fix only after two large, admissible performance witnesses plus all semantic probes."""
from live import *
from pack import wr
import tempfile
S='heredoc-quote-rewind'
def main():
 p=R/'nrepairpool'/S;w=R/'sedfastwork'/S;w.parent.mkdir(exist_ok=True);shutil.copytree(p,w,dirs_exist_ok=True)
 for d in ('sedfastready','sedfastmeta','sedfastpool','sedfast-admit'):(R/d).mkdir(exist_ok=True)
 slow=read(R/'nrepairmeta'/(S+'.json'));dg=slow['dg'];bench=(R/'logs/sedbench').read_text().splitlines();new=(R/'logs/sedfaster').read_text().splitlines()
 assert len(bench)==len(new)==2 and float(bench[-1].split()[2])>10 and float(new[-1].split()[2])<5
 indir=R/'critique-rulings'/S;indir.mkdir(exist_ok=True);js(indir/(dg+'.json'),dict(status='DROP',source='desk-confirmed',method='sed',dg=dg,evidence='Numerically correct on 354 semantic documents, but a valid 1600-line document used '+bench[-1].split()[2]+' CPU seconds against the explicit 10 second allowance.'))
 sh=w/'solution/solve.sh';sh.write_text(sh.read_text().replace((R/'sedfix/filter.sed').read_text(),(R/'sedfix/faster.sed').read_text()))
 f=w/'tests/fixtures.py';text=f.read_text().replace('def cases(seed):','def semantic_cases(seed):')
 text+="""
def cases(seed):
 yield from semantic_cases(seed)
 # Full but legal viewer documents, close to the total byte and line limits.
 for n,k in ((400,490),(1600,122)):
  yield "<<- 'a0'\\n"+('\\t'+('K'*(k-5))+'$a\\n')*(n-2)+'\\ta0\\n'
"""
 f.write_text(text)
 z=subprocess.run(['docker','run','--rm','--network=none','--cpus=1','--memory=500m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(w/'tests')+':/tests:ro','-v',str(R/'sedfix')+':/claim:ro','-v',str(w/'solution')+':/sol:ro','python:3.12-slim-bookworm','sh','-ec','mkdir -p /work; sh /sol/solve.sh; python3 /claim/check.py'],capture_output=True,timeout=110)
 if z.returncode:raise ValueError(z.stderr.decode()[-1100:])
 n=int(z.stdout);v=dict(s=S,method='sed',dg=digest(w),orig=dg,ok=True,route='streaming-buffer-fix',cases=n,slow_cpu=float(bench[-1].split()[2]),fast_cpu=float(new[-1].split()[2]))
 if not (R/'sedfastready'/S).is_dir():shutil.copytree(w,R/'sedfastready'/S)
 js(R/'sedfastmeta'/(S+'.json'),v);print(v,flush=True)
if __name__=='__main__':main()
