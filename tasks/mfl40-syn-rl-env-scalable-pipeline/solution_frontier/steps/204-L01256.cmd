python3 - <<'PY'
from pathlib import Path
from sample import *
from collections import Counter
st=stats();print(Counter(x[1] for v in st.values() for x in v));print([(n,v) for (n,h),v in st.items() if any(y=='F' for x,y in v)])
PY
cat scheduler.json; cat logs/releng-ideas | tail -4; ls near | wc -l; tail -3 logs/manual-review