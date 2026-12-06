python3 - <<'PY'
from pathlib import Path
import json
j=json.loads(Path('/var/log/rsi/research/final-validation.json').read_text())
assert not j['issues'] and j['folders']==j['format']['format_ok']==j['checks']['original_harness_reports']==j['checks']['exact_admission']==j['checks']['reviewed_positive']==400 and not j['checks']['reviewed_negative']
Path('/tmp/lab/FREEZE_COMPLETE').touch()
PY
python3 cap_study.py save