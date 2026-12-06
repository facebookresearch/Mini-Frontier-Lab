python3 - <<'PY'
from pathlib import Path
from pack import R
from sample import stats,read
from collections import Counter
fs=sorted((R/'studies').glob('*/out/run/*/result.json'),key=lambda x:x.stat().st_mtime,reverse=True);print([ (f.parent.name,read(f).get('category'),round(read(f).get('timings',{}).get('agent_seconds',0)/60,1)) for f in fs[:3]]);print(Counter(v for g in stats().values() for _,v in g))
PY
cat /tmp/lab/logs/lineage-review | tail -3; ls /tmp/lab/archive-guides | wc -l; ls /tmp/lab/legacy_write | wc -l