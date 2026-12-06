python3 - <<'PY'
from pack import R
from sample import read
from select_rules import qverdict
from collections import Counter
for fam in ['fieldbook','repo','archive','manual','coupled']:
 print('FAMILY',fam)
 rows=[]
 for j in (R/'stats').glob('*.json'):
  st=read(j);n=j.stem
  if st.get('fam')!=fam:continue
  v,q,q2=qverdict(n,st['hash'])
  if v is not False:continue
  t=q2 or q;rows.append((n,str(t.get('issues') or t.get('why') or t.get('note') or t.get('evidence') or t)[:500]))
 print('\n'.join('  '+n+'  '+r for n,r in rows[:12]));print('total',len(rows))
PY