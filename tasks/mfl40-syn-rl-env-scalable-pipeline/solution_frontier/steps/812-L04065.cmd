cat /app/context/recipes/2-astra62-codex/forge/WORKING.md | head -34 | cut -c1-600; python3 - <<'PY'
import json
from pathlib import Path
v=json.loads(Path('/app/context/recipes/4-current-solution/replay_notes.json').read_text())
for a in v['notes'][::3]:print(a['trial'][:210])
PY