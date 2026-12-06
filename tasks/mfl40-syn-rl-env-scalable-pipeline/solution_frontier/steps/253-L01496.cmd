cat /tmp/lab/confirm/conda-build-match.json | head -c 430; rg 'Initial|initial|running' /var/log/rsi/research/NOTES.md | wc -l; python3 - <<'PY'
from sample import *
from collections import Counter
q=stats();print(Counter(b for l in q.values() for k,b in l));print([(n,v) for (n,h),v in q.items() if any(b=='F' for k,b in v)][:12])
PY