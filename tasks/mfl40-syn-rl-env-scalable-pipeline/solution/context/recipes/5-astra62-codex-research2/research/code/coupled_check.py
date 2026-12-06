"""Measure the isolated-pulse decoder, simple settings baselines and native examples on independent generated jobs."""
from pathlib import Path
import os,sys,random,json,sqlite3,tempfile
sys.path.insert(0,'/work');import scan_profile,scan_book
from readback import reading
def main():
 r=random.Random(112313);metrics=[];guide=None
 for i in range(7):
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'new.db';scan_profile.build(str(path),r.randrange(1<<61),1+i%4,reading);c,b,qs,groups=scan_book.load(path);known={}
   for _ in range(len(qs)+1):
    before=len(known)
    for _,kind,bias,div,links,y in groups:
     if kind!='integral' or div!=1:continue
     m=[(k,g) for k,g in links if k not in known and g]
     if len(m)==1:
      a,g=m[0];t=y-bias-sum(g*known[k] for k,g in links if k in known)
      if t%g==0:known[a]=t//g
    if len(known)==before:break
   trials=[[a for a,_ in b],[z for _,z in b],[(a+z)//2 for a,z in b],*[ [r.randint(a,z) for a,z in b] for _ in range(8)]]
   passed=0
   for x in trials:
    vals={p:reading(x,q,c) for p,q in qs.items()};passed+=all(scan_book.weighted_counter(k,b,d,l,vals)==v for _,k,b,d,l,v in groups)
   metrics.append(dict(pulses=len(qs),peeled=len(known),rows=len(groups),single=sum(len(links)==1 for _,_,_,_,links,_ in groups),unquantized=sum(k=='integral' and d==1 for _,k,_,d,_,_ in groups),trivial=passed))
   if guide is None:
    ids=list(qs)[:4];xs=trials[:3]
    guide={'config':c,'settings':xs,'probes':[qs[k] for k in ids],'readings':[[reading(x,qs[k],c) for k in ids] for x in xs]};assert len(json.dumps(guide))<12000
 assert all(v['pulses']>=3 and v['peeled']==0 and v['single']==0 for v in metrics)
 assert sum(v['trivial']==0 for v in metrics)>=6,'easy calibration despite coupled logger'
 print(json.dumps(dict(records=metrics,example=guide)))
if __name__=='__main__':main()
