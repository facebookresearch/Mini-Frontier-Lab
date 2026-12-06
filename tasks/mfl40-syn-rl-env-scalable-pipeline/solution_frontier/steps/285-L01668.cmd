python3 - <<'PY'
from sample import *
from collections import Counter
print('native secondary',Counter((read(R/'stats'/f.name).get('fam'),read(f).get('ok')) for f in (R/'audit2').glob('*.json')))
for f in list((R/'audit2').glob('*.json')):
 q=read(f)
 if not q.get('ok') and read(R/'stats'/f.name).get('fam')=='archive':print(f.stem,str(q.get('issues'))[:650]);break
PY
ls resolution/*/*-spec2.json 2>/dev/null | wc -l; tail -6 logs/resolve2; rg -l 'archive_docs' stats/*.json | wc -l