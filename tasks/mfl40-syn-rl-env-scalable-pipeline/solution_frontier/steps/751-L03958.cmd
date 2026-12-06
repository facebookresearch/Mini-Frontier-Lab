python3 - <<'PY'
from pathlib import Path
p=Path('select_rules.py');s=p.read_text();s=s.replace(" old=read(R/'old-compat'/n/(h+'.json'))", " late=geth('lateqa',n,h)\n if late.get('ok') is False:return False,{},late\n diagnostic=read(R/'diagnostic-crosswalk'/n/h/'review.json')\n if diagnostic.get('verdict')=='needs_documentation':return False,{},diagnostic\n old=read(R/'old-compat'/n/(h+'.json'))");s=s.replace(" if any(read(R/'lineage-review'", " if late.get('ok') is True or any(read(R/'lineage-review'");p.write_text(s)
PY
python3 -m py_compile select_rules.py
python3 -u resume_lanes.py curate