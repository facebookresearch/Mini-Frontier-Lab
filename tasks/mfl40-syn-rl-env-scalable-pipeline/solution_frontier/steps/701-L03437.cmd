cat cand/raft-checkpoint-replay/solution/solve.sh; tail -14 cand/raft-checkpoint-replay/instruction.md; python3 - <<'PY'
import json
from pathlib import Path
j=json.loads(Path('cards/raft-checkpoint-replay.json').read_text());print('cards',[(c.get('name'),str(c.get('steps',c.get('observations','')))[:120]) for c in j][:24]);print('example',j[12].keys())
PY