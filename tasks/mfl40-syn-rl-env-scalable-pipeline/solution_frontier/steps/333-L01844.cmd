ls /tmp/lab/manual/progress | head -3; python3 - <<'PY'
from pathlib import Path
import json
print(Path('/var/log/rsi/staged_at').read_text());print(Path('/tmp/lab/legacy_write').is_dir()); print([x for x in Path('/tmp/lab/cand').glob('*portable')][:3]);
PY