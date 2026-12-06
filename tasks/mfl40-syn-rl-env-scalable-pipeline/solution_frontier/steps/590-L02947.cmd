python3 - <<'PY'
from sample import stats,read
from pack import R
from collections import Counter
print(Counter(s for vals in stats().values() for _,s in vals))
j=read(R/'durable-panel.json');print(len(j),Counter(x['group'] for x in j.values()))
PY
tail -n 5 logs/durable-cohort; tail -n 4 logs/transfer