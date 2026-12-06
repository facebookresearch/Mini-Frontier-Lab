python3 - <<'PY'
from pathlib import Path
from collections import Counter
from pack import R
from sample import read
import re
O=Path('/app/output/tasks');rows=[]
for p in O.iterdir():
 if not p.is_dir():continue
 s=(p/'instruction.md').read_text();ss=s.split('Implement **/work/')[0].split('Write **/work/')[0]
 for pat in [r'(?i)(?:python|function|code|program|pseudocode) [^\n.]{0,50}below',r'(?i)following (?:python |reference )?(?:function|listing|code|pseudocode)\b',r'(?i)(?:see|given in|find in)\s+`?/?work/[A-Za-z0-9_.-]+',r'(?i)the hidden']:
  m=re.search(pat,ss)
  if m:rows.append((pat[:17],read(R/'stats'/(p.name+'.json'))['fam'],p.name,m.group(0)))
print(Counter(x[0] for x in rows));print(*rows[:23],sep='\n')
PY