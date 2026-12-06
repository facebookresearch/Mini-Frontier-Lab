python3 - <<'PY'
from pathlib import Path as P
from sample import read
for f in P('transfer').glob('*.json'):
 v=read(f)
 if v.get('group')=='sqlvm' and v.get('passed')==1:
  a=P('cand')/v['donor'];b=P('cand')/v['recipient'];print(v['donor'],v['recipient']);print((a/'solution/solve.sh').read_text()[:550]);print('recipient',(b/'solution/solve.sh').read_text()[:300]);print([q.name for q in (a/'solution').iterdir()]);print((b/'tests/test.sh').read_text()[:450]);break
PY