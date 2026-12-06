python3 - <<'PY'
from pack import R
from collections import Counter
for dr,pat in [('sqlvm','*/error'),('synth','*/error'),('bridge','*/pack.err')]:
 fs=list((R/dr).glob(pat));print('\n',dr,len(fs));c=Counter()
 for f in fs:
  q=f.read_text().strip().splitlines();e=q[-1];e=e.split('ValueError:')[-1];base=e.split('seed=')[0] if 'seed=' in e else e[:115];c[base]+=1
 print(*c.most_common(20),sep='\n')
PY