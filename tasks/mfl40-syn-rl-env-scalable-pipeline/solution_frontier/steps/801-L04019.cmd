python3 - <<'PY'
from freeze_writers import own
print(own())
PY
ps x -o pid,comm,args | rg -F 'diagnostic_contracts.py' | cut -c1-125 | head -6