cat > repaired_trials.py <<'PY'
"""Default unmodified sample.sh on newly admitted in-place maintenance and corrected manuals, unused exact first seeds."""
from pathlib import Path
from pack import R
from sample import read,stats
from select_rules import geth,qverdict
from sched import go
import time
if __name__=='__main__':
 res=stats();opts=[]
 for f in (R/'stats').glob('*.json'):
  n=f.stem;s=read(f);h=s.get('hash');fam=s.get('fam');w=3 if s.get('audit_diagnostics_clarified') else 2 if s.get('dispatch_fix') else 1 if fam=='repo' and s.get('confirmed_handoffs') else 0
  if not w or not h or not geth('adm',n,h).get('ok') or 1 in {k for k,o in res.get((n,h),[])} or qverdict(n,h)[0] is False:continue
  opts.append((w,n,h))
 group=sorted(opts,reverse=True)[:5];print(time.strftime('%H:%M:%S'),group,flush=True)
 if group:go(group,[1])
PY
python3 -u repaired_trials.py > logs/repaired-trials 2>&1