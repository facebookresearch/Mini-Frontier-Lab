python3 - <<'PY'
from pack import R
from sample import read
for fam in ['coupled','campaign-long','repo','fieldbook','stress','scan','sqlvm']:
 a=next(( (p.stem,read(p)) for p in (R/'stats').glob('*.json') if read(p).get('fam')==fam),None);print(fam,a[0],[(k,str(v)[:80]) for k,v in a[1].items() if k in ('core','parent','base','parent_task','prior','hash','source_method','fam','parent_hash')])
PY
cat /tmp/lab/logs/lineage-review | tail -4; cat /tmp/lab/logs/raft-audit-fix; cat /tmp/lab/branch_in.py | tail -8; rg -n 'qverdict|rows\[' /tmp/lab/validate_final.py | tail -5