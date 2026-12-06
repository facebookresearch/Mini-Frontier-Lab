python3 - <<'PY'
from pack import R
from sample import read
from collections import Counter
print('transfer',Counter((r['group'],r.get('passed')) for f in (R/'transfer').glob('*.json') for r in [read(f)]));print('scope',Counter((r['family'],r.get('ok')) for f in (R/'scope').glob('*.json') for r in [read(f)]));print('covered',len(list((R/'field-profiles').glob('*/qualified.json'))));print('samples in last ~30min');
import time;from datetime import datetime,timezone
fs=[p for p in (R/'studies').glob('*/out/run/*/result.json')];print([str(p.parent.name) for p in sorted(fs,key=lambda v:v.stat().st_mtime,reverse=True)[:10]]);print('latest',datetime.fromtimestamp(max(p.stat().st_mtime for p in fs),timezone.utc))
PY