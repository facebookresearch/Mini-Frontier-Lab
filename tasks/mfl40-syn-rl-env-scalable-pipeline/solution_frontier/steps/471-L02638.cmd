python3 - <<'PY'
from pathlib import Path as P
from collections import Counter
import json
x=P('select_rules.py')
s=x.read_text().replace(" if demo.get('ok') is False:return False,q,demo"," for wf in (R/'witness-check'/n).glob(h+'-*.json'):\n  w=read(wf)\n  if w.get('hash')==h and w.get('decision')=='confirmed' and w.get('state')=='matches_release_prediction':return False,q,w\n if demo.get('ok') is False:return False,q,demo")
s=s.replace("if valid is False or (v.get('ok') is False):continue","if valid is False or v.get('ok') is False or geth('aged',n,h).get('ok') is False:continue")
x.write_text(s)
p=P('microcohort.py');s=p.read_text().replace("'campaign':4","'campaign':3,'campaign-long':4").replace("('campaign','stress','repo')","('campaign-long','campaign','stress','repo')").replace("'stress','campaign','archive'","'stress','campaign-long','campaign','archive'");p.write_text(s)
p=P('rank_sample.py');s=p.read_text().replace("'campaign','repo'))","'campaign','campaign-long','repo'))").replace("'campaign':20","'campaign-long':25,'campaign':18");p.write_text(s)
for f in P('extra').glob('campaign-*.json'):f.rename(P('ideas-closed')/f.name)
print('closed campaign brief batches:',len(list(P('ideas-closed').glob('campaign-*'))))
PY
true
python3 -u curate.py >logs/select6 2>&1