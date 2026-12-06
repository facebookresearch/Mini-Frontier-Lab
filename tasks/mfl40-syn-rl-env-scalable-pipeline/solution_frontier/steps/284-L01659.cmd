python3 - <<'PY'
from sample import *
from collections import Counter
s=stats();print(Counter(b for v in s.values() for k,b in v));print([(n,v) for (n,h),v in s.items() if any(b=='F' for k,b in v)][:20]);print('spec2',Counter(read(f).get('ok') for f in (R/'spec2').glob('*.json')));print('dedup',Counter(read(f).get('same') for f in (R/'near').glob('*.json')))
PY
ls /tmp/lab/cand | wc -l; tail -3 logs/manual-review; tail -3 logs/synth-pack; tail -3 logs/stress-pack; tail -3 logs/split-legacy; du -sh /tmp/lab