python3 - <<'PY'
from sample import *
from collections import Counter
v=stats();d=[(n,h[:7],k) for (n,h),rr in v.items() for k,c in Counter(k for k,b in rr).items() if c>1];print('duplicate instance/seed',len(d),d[:10]);print(Counter(b for l in v.values() for k,b in l));print('learner replay',Counter(read(f).get('pass_original') for f in (R/'learner').glob('*/*/*/original.json')));print('separations',[(f.parents[2].name,read(f).get('tested')) for f in (R/'learner').glob('*/*/*/comparison.json') if not read(f).get('mismatch') and read(f).get('tested')])
PY
ls coverage/*.err 2>/dev/null | wc -l; tail -4 logs/learner-triage; tail -3 logs/releng-mod; ls extra | rg '^campaign' | wc -l; ls -U archive-guides/*/summary | wc -l