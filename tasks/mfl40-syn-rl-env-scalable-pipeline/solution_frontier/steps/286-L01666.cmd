python3 - <<'PY'
from sample import *
from collections import Counter
files=list((R/'learner').glob('*/*/*/comparison.json'));C=Counter();i=0
for f in files:
 r=read(f);a=read(f.parent/'generalize.json');c=str((r.get('mismatch') or [[0,0,r.get('state','pass')]])[0][-1])[:120];C[c]+=1
 if i<4:print(f.parents[2].name,str(a)[:320],str(r)[:260]);i+=1
print(C.most_common(8))
PY
rg -n 'baseline_max|example =' verify.tpl; rg -n 'budget|issue' /tmp/lab/logs/qa | tail -2 | cut -c1-200