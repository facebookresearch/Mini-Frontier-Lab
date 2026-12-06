cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
import json,random
for folder in ['adm','probe','rank','learner','resolution','blind','additional','legacy_write','coverage','history']:
 f=next((x for x in Path(folder).rglob('*.json') if x.stat().st_size<15000),None)
 if f:print(f,f.read_text()[:800])
print('qwen progress')
for p in list(Path('studies').glob('*/out/run/*portable*'))[-3:]:
 print(p.name,[f.name for f in p.iterdir()] if p.is_dir() else '')
PY