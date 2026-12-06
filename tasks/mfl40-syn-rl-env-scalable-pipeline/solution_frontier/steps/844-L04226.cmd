rg -n 'regrade|nop[0-9]|probes|probe_pass' /app/harness/harness_ext/admission.py | tail -27; cat /tmp/lab/tmp/copies-*/check_results/legacy-rational*/oracle1/verifier/reward.txt 2>/dev/null || true; python3 - <<'PY'
from pathlib import Path
from sample import read
from collections import Counter
from pack import R
import time
c=Counter()
for f in (R/'studies').glob('s*/out/run/*/result.json'):
 j=read(f);c[j.get('category'),j.get('agent_exit')]+=1
print(c)
PY