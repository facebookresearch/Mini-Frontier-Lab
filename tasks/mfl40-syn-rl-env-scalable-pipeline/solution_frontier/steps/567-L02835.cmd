python3 - <<'PY'
from pathlib import Path as P
from sample import read
import hashlib,collections
for fam,entry in [('scan','commission.py'),('synth','recover.py'),('campaign','plan.py'),('campaign-long','plan.py'),('archive','portable.py')]:
 a=[];fis=[]
 for f in P('stats').glob('*.json'):
  s=read(f);p=P('cand')/f.stem/'solution'
  if s.get('fam')==fam and p.is_dir():
   a.append(hashlib.sha256(b''.join(q.read_bytes() for q in sorted(p.glob('*.py')))).hexdigest())
   if (p/entry).exists():fis.append(hashlib.sha256((p/entry).read_bytes()).hexdigest())
 print(fam,len(a),len(set(a)),collections.Counter(a).most_common(2),len(set(fis)))
PY