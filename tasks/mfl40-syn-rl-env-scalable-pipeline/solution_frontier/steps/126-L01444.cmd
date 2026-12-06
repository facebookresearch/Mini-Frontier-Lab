python3 - <<'PY'
from pathlib import Path
p=Path('/tmp/lab/desugar.py');s=p.read_text();s=s.replace("v=self.temp();els=n.orelse;n.orelse=[];n.body=[y for a in n.body for y in ((b if isinstance(b,list) else [b]) if (b:=Breaks(v).visit(a)) is not None else [])];return", "v=self.temp();els=n.orelse;n.orelse=[];new=[]\n  for a in n.body:\n   b=Breaks(v).visit(a)\n   if b is not None:new.extend(b if isinstance(b,list) else [b])\n  n.body=new;return");p.write_text(s)
PY
cd /tmp/lab && python3 -m py_compile desugar.py pscompile.py jqcompile.py sqlcompile.py sqlvm_lane.py
pkill -TERM -f '^python3 -u sqlvm_lane.py' || true
cd /tmp/lab && python3 -u sqlvm_lane.py >> logs/sqlvm 2>&1