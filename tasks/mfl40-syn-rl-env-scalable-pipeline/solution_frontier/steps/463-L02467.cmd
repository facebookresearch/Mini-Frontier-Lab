python3 - <<'PY'
from pathlib import Path as P
from collections import Counter
import json
for pat in ['field-repair/*/*','witness-check/*/*','aged/*.json','repo-drafts/*/*','long-campaign/*/*','control-probe/*.json','sql-recovery/*/*','from-c/*/*','archive-guides/*/*']:
 v=list(P().glob(pat));print(pat,len(v),Counter(f.name if len(f.name)<50 else f.suffix for f in v).most_common(8))
PY