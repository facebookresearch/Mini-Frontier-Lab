python3 - <<'PY'
from pathlib import Path
p=Path('pack.py');s=p.read_text().replace("('synth','releng','diagnose','qualification')","('synth','releng','diagnose','qualification','campaign')");p.write_text(s)
PY
python3 -u extra_author.py campaign 56 > logs/campaign-auth 2>&1