python3 - <<'PY'
import json
from pathlib import Path
from pack import R,dg
from sample import read
O=Path('/app/output/tasks');p=next(p for p in O.iterdir() if p.is_dir());h=dg(p);j=read(R/'adm'/(p.name+'.json'));d=R/'checks'/j['batch']/'check_results';print(p.name,j);print(read(d/p.name/'task.json'));print((d/'format.jsonl').read_text().splitlines()[:1]);print(d)
PY