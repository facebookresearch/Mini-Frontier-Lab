cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from sample import read
n='raft-checkpoint-replay'
for f in Path('resolution',n).glob('*.json'):print(f.name, str(read(f))[:1150])
for dr in ['spec2','qa','confirm']:
 v=read(Path(dr)/(n+'.json'));print(dr,v.get('hash'),str(v.get('issues'))[:950])
f=Path('cand',n,'instruction.md');s=f.read_text()
for i,l in enumerate(s.splitlines()):
 if any(x in l.lower() for x in ['conflict','term mismatch','truncate','snapshot boundary']):print(l[:280])
PY