python3 - <<'PY'
from sample import *
from collections import Counter
s=stats();print(Counter(b for rr in s.values() for k,b in rr));print([(n,v) for (n,h),v in s.items() if any(b=='F' for k,b in v)][:12]);print(Counter(read(R/'stats'/(n+'.json')).get('fam') for (n,h),rs in s.items() if any(b=='O' for k,b in rs)))
PY
ls -U extra | rg '^releng' | wc -l; tail -3 logs/releng-mod; tail -5 logs/near; ls near | wc -l; du -sh /tmp/lab