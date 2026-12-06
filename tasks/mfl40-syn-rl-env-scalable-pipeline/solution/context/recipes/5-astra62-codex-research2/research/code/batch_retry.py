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
