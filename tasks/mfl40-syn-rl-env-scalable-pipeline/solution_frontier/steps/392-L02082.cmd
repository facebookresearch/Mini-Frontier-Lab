cd /tmp/lab && cat > trace_compare.py <<'PY'
from pathlib import Path
import json,sys
from pack import R,write
from sample import read
from learner_diff import artifact
from blind import probe,entry
def go(n,k):
 for key in (R/'studies').glob('s*/key.json'):
  j=read(key)
  if n not in j:continue
  td=key.parent/'out/run'/f'{n}--seed-{k}';rr=read(td/'result.json')
  if rr.get('category')!='unresolved':continue
  snap=key.parent/'tasks'/n;h=j[n]['hash'];st=read(R/'stats'/(n+'.json'));ent=entry(st['fam'],n);arts=artifact(read(td/'trajectory.json'),ent)
  logs=[]
  for i,source in enumerate(arts[:2]):
   a,b=probe(snap,source,ent);c,d=probe(R/'cand'/n,source,ent)
   logs.append(dict(i=i,old=a,old_diagnostic=b[-850:],new=c,new_diagnostic=d[-850:],artifact_chars=len(source)))
  f=R/'failure-replays'/n/(h+'-'+str(k)+'.json');write(f,json.dumps(dict(old_hash=h,new_hash=st['hash'],artifacts=len(arts),results=logs)))
  print(n,str(logs)[:2500]);return
if __name__=='__main__':go(sys.argv[1],int(sys.argv[2]))
PY
python3 -u trace_compare.py raft-checkpoint-replay 1 > logs/raft-replay 2>&1