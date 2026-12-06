cat > /tmp/lab/cap_study.py <<'PY'
"""Measure transfer-risk concentration in the same frozen eligible pool; never infer learner failures from it."""
from pathlib import Path
from collections import Counter
import json,sys,time,contextlib,warnings
from sample import stats,read
from pack import R
from author import deny
from select_rules import scores,duplicates
from diversify import choose,signature
def study():
 s=stats();dp=duplicates();ex=set((R/'exclude.txt').read_text().split());eligible=[]
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  for r in scores(s):
   if r[8] is not True or r[1] in ex or deny.search(r[1]+' '+r[4]+' '+str(read(R/'work'/(r[1]+'.info')).get('idea',''))):continue
   eligible.append(r)
 def native(r):return r[5] in ('scan','synth','coupled')
 def solve_counts(rr):
  c=Counter(x for r in rr for _,x in s.get((r[1],r[2]),[]))
  return {k:c[k] for k in ['S','F','O','U']}
 un=choose(eligible,400,dp);base={r[1] for r in un}
 measures={}
 for cap in [24,40,56,400]:
  seen=set();rr=[];n=0
  for r in choose(eligible,10000,dp):
   if len(rr)>=400:break
   if native(r) and n>=cap:continue
   rr.append(r);n+=int(native(r))
  measures[str(cap)]={'n':len(rr),'devices':n,'signatures':len({signature(r[3],r[5]) for r in rr if native(r)}),'changed_slots':len(base-{r[1] for r in rr}),'new_families':dict(Counter(r[5] for r in rr if r[1] not in base)), 'qwen':solve_counts(rr),'replacement_qwen':solve_counts([r for r in rr if r[1] not in base])}
 v=dict(utc=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),eligible=len(eligible),policies=measures);print(json.dumps(v));return v
if __name__=='__main__': study()
PY
python3 cap_study.py