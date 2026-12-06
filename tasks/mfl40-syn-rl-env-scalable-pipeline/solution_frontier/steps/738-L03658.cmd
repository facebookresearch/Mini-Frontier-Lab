python3 - <<'PY'
from pathlib import Path
p=Path('profile_restore.py');s=p.read_text().replace('import tempfile,shutil,re,time,json,os,subprocess','import tempfile,shutil,re,time,json,os,subprocess,ast');s=s.replace("m=re.search(r'(?m)^def make\\((\\w+),\\s*(\\w+)\\)\\s*:',src);assert m and len(re.findall(r'(?m)^def make\\(',src))==1", "m=re.search(r'(?m)^def make\\(',src); a=next(x for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name=='make');assert m and len(a.args.args)==2 and len(re.findall(r'(?m)^def make\\(',src))==1");p.write_text(s)
PY
cat > batch_retry.py <<'PY'
from concurrent.futures import ThreadPoolExecutor
from pack import R
from sample import read
from sql_batch_study import investigate
from profile_restore import repair
with ThreadPoolExecutor(5) as ex:
 n='step-ratio-optimizer-sqlview';p=R/'cand'/n;h=read(R/'stats'/(n+'.json'))['hash'];fs=[ex.submit(investigate,p,h,'reference')] if not (R/'sql-batches'/n/h/'reference.json').is_file() else []
 for f in (R/'profile-recovery').glob('*/*/error'):
  n=f.parent.parent.name;h=f.parent.name
  if read(R/'stats'/(n+'.json')).get('hash')==h:fs.append(ex.submit(repair,R/'cand'/n,h,read(R/'sql-batches'/n/h/'reference.json')))
 for j in fs:j.result()
PY
python3 -u batch_retry.py > logs/batch-retry 2>&1