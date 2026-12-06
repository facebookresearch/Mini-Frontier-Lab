cd /tmp/lab && python3 - <<'PY'
from sample import read
from pathlib import Path
g=read(Path('audit2/heterogeneous-key-window-portable.json'))
print([(j.get('where','')[:200],j.get('requirement','')[:170]) for j in g.get('issues',[])])
n='elf-note-build-manifest-portable'
for q in Path('demorun').glob(n+'.json'):
 j=read(q);print('edits',[(len(c.get('edits',[])),len(c.get('issues',[]))) for c in j['cases']]);print(list(j['cases'][0]))
print('new models',len(list(Path('modules').glob('*/semantics.py'))))
PY
ls /tmp/lab/logs | wc -l; ls /tmp/lab/portqa | wc -l