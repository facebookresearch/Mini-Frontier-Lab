from pathlib import Path
import json,shutil,time,hashlib,os,sys,collections,random
from pack import dg
from author import deny
from sample import read,stats
R=Path('/tmp/lab');out=Path('/app/output/tasks')
def choose():
 from select_rules import scores,duplicates
 res=stats();excl=set((R/'exclude.txt').read_text().split()) if (R/'exclude.txt').exists() else set();dups=duplicates()
 rows=scores(res);filtered=[];cores=set()
 for r in rows:
  if r[1] in excl or deny.search(r[1]+" "+r[4]+" "+str(read(R/"work"/(r[1]+".info")).get("idea",""))):continue
  core=dups.get(r[4],r[4])
  filtered.append(r)
 if (R/'POSITIVE_ONLY').exists():
  positive=[r for r in filtered if r[8] is True]
  if len({dups.get(r[4],r[4]) for r in positive})>=400:filtered=positive
 from diversify import choose as balance
 rows=[r[:4] for r in balance(filtered,400,dups)];wanted={r[1] for r in rows}
 from publish import publish
 publish(rows,out)
if __name__=='__main__':
 while not (R/'SELECT_STOP').exists():
  choose()
  if 'once' in sys.argv:break
  time.sleep(8)
