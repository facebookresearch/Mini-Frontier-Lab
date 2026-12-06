python3 - <<'PY'
from pathlib import Path as P
from sample import read
from collections import Counter
c=Counter();a=Counter()
for f in P('stats').glob('*.json'):
 s=read(f);j=read(P('adm')/f.name);n=f.stem
 if (P('cand')/n).exists():
  if s.get('hash')!=j.get('hash'):c[s.get('fam')]+=1
  elif j.get('ok'):a[s.get('fam')]+=1
print('queue',c)
print('admitted',a.most_common(8))
PY
rg 'TOTAL|folders;' /var/log/rsi/research/FINAL-MEASUREMENTS.md