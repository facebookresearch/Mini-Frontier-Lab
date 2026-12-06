cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
for n in ['ragged-stripe-transcoder','wordline-byte-lane-rom','font-subset-ligatures','retiming-filter']:
 w=Path('legacy_write')/n
 print(n, (w/'method').read_text(),(w/'program.py').read_text().splitlines()[:5],(w/'program.py').read_text().splitlines()[-4:])
PY
head -20 /tmp/lab/legacy_write/ragged-stripe-transcoder/cases.py; head -10 /tmp/lab/legacy_write/retiming-filter/cases.py; cat /tmp/lab/legacy_write/ragged-stripe-transcoder/idea | head -c 300