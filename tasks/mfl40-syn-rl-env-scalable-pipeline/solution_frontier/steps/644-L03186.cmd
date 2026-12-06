python3 - <<'PY'
from pathlib import Path
from collections import Counter
from sample import read
from pack import R
for dr,pat,by in [('field-profiles','*/arcs.json','unique_paths'),('partial-replay','*/*/*.json','state'),('scope','*.json','ok'),('repo-recovery','*/*',''),('artifact-transfer','*.json','artifact_replay'),('transfer','*.json','group'),('legacy_write','*/method',''),('coupled-study','*/error*',''),('repo-drafts','*/pack.error',''),('fieldbook','*/*','')]:
 ps=list((R/dr).glob(pat));print(dr,len(ps),Counter(read(f).get(by) for f in ps) if by else Counter((p.read_text().strip() if p.name=='method' else p.name.split('-')[0]) for p in ps if p.is_file()).most_common(20))
PY