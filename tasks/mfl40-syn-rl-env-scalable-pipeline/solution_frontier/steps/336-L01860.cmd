cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from sample import read
from collections import Counter
m=[]
for f in Path('work').glob('*.info'):
 s=read(f)
 from author import deny
 if deny.search(f.stem+' '+str(s.get('idea',''))):m.append((f.stem,s.get('fam'),deny.search(f.stem+' '+str(s.get('idea','')))[0]))
print('excluded actual briefs',m)
PY
for f in /tmp/lab/logs/{campaign-auth,stress-pack,releng-mod,new-cases}; do tail -2 "$f"; done