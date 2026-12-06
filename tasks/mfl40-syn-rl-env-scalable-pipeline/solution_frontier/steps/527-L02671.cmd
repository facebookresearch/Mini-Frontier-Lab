cat witness_in.py; python3 - <<'PY'
from pathlib import Path as P
from sample import read
for n in ('decimal-accumulator-portable','rope-graphemes-portable'):
 print(n,read(P('crossqa')/(n+'.json')).get('issues'))
PY