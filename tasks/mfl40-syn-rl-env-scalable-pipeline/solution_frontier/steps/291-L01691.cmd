cat /tmp/lab/metrics.py | tail -10; tail -5 /tmp/lab/logs/synth-pack; tail -6 /tmp/lab/logs/near; python3 - <<'PY'
from sample import *
from collections import Counter
print('packager results',Counter(read(f)['fam'] for f in (R/'stats').glob('*.json')).most_common(25))
PY
ls -U additional/*/additional.py 2>/dev/null | wc -l; ls split_legacy.py; df -h /tmp | tail -1