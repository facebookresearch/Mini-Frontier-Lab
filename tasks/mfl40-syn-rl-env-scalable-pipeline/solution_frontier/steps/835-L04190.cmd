python3 - <<'PY'
from pathlib import Path
import json
r=next(iter(Path('/tmp/lab/tmp').glob('copies-*')),None)
if r:
 print('copy-repeat source reports',[(v.parent.name,json.loads(v.read_text()).get('admitted')) for v in (r/'check_results').glob('*/task.json')]);print((r/'run.log').read_text()[-650:])
else: print('copy-repeat record',Path('/var/log/rsi/research/frozen-copy-repeat.json').is_file())
PY
ls -lh /var/log/rsi/research/frozen-copy-repeat.json 2>/dev/null || true; head -9 /var/log/rsi/research/FINAL-MEASUREMENTS.md