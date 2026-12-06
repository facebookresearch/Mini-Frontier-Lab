rg -n 'Frozen|As a sensitivity|Max devices|The final cap|Minutes|contrast|Time' /var/log/rsi/research/REPORT.md | cut -c1-400; ls -lat /var/log/rsi/research | head -22; python3 - <<'PY'
from sample import stats
from collections import Counter
print(Counter(t for a in stats().values() for _,t in a))
PY