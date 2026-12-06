python3 - <<'PY'
from sample import *
from collections import Counter
z=stats();print(Counter(b for v in z.values() for k,b in v));print([(n,rs) for (n,h),rs in z.items() if any(b=='F' for k,b in rs)][:20]);print('coverage',len(list((R/'rank').glob('*.json'))));print('QA2',len(list((R/'audit2').glob('*.json'))))
PY
ls -U additional/*/additional.py 2>/dev/null | wc -l; tail -4 logs/split-legacy; ls -U legacy_write/*/program.py 2>/dev/null | wc -l; curl -s http://127.0.0.1:8002/metrics | rg '^vllm:num_requests_waiting\{'