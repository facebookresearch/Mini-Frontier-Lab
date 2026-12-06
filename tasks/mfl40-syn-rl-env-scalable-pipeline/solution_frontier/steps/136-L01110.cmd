python3 - <<'PY'
from pathlib import Path
p=Path('/tmp/lab/adjudicate.py');s=p.read_text().replace("],'q',7200,.16,True)", "],'q',2900,.15,False,json_mode=True)");p.write_text(s)
p=Path('/tmp/lab/metrics.py');s=p.read_text().replace("fam in ('bank','mathbank','manual','sqlvm','bridge')","fam in ('bank','mathbank','manual','sqlvm','bridge','synth')");p.write_text(s)
PY
touch /tmp/lab/BANK_STOP
pkill -TERM -f '^python3 -u adjudicate.py' || true
cd /tmp/lab && python3 -u adjudicate.py >> logs/confirm 2>&1