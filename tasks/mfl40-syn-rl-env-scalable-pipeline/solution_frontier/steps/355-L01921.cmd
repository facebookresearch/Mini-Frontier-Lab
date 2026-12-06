cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
p=Path('cand/r-group-window-portable/environment/work/EXAMPLE.md');s=p.read_bytes();print(repr(s[s.find(b'Standard output'):s.find(b'Standard output')+190]))
print('counts',s.count(b'\r\n'),s.count(b'\n'))
PY
rg -n 'decode|text|rstrip|splitlines' /tmp/lab/manual/driver.tpl | head -20