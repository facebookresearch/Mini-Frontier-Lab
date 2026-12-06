cd /tmp/lab && rg -n 'empty|start|first|moves|return' cand/gcode-fixture-origin/solution/solve.sh | head -38
python3 - <<'PY'
from pathlib import Path
from sample import read
for p in Path('studies').glob('*/tasks/gcode-fixture-origin'):
 env=p/'environment/work'
 import importlib.util
 s=importlib.util.spec_from_file_location('gcodeprof',env/'profiles.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 job=m.make(4258955515200042513,1)
 print(job['bounds'],job['start'],job['moves'][0]);break
PY
cat /tmp/lab/logs/demo-fix | tail -6; head -35 /tmp/lab/logs/replica0-relay