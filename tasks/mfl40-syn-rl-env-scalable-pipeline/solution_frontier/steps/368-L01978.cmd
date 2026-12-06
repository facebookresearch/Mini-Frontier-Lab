cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
import json
from sample import read
n='raft-checkpoint-replay';s=read(Path('stats')/(n+'.json'));print(s);print([(dr,read(Path(dr)/(n+'.json')).get('ok'),str(read(Path(dr)/(n+'.json')).get('issues',''))[:240]) for dr in ['qa','confirm','spec2','demorun']]);print('gcode',read(Path('stats/gcode-fixture-origin.json')))
print('full campaigns', len(list(Path('extra').glob('campaign*'))))
PY
cat /tmp/lab/logs/microcohort | tail -3