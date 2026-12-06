cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
import json
for p in Path('studies').glob('*/out/run/gcode-fixture-origin--seed-1/result.json'):
 j=json.loads(p.read_text());print({k:j.get(k) for k in ['category','agent_exit','reward','format_error_at_token_cap']});f=p.parent/'verifier/test-output.txt';print(f.read_text()[-900:] if f.exists() else list((p.parent/'verifier').glob('*')))
PY
rg -n 'ValueError|SyntaxError|Traceback' /tmp/lab/manual/progress/lua-lexical-cell-inspector.error | head -8; ls -la /tmp/lab/cand/kerning-pair-orthogonal-projection/tests/ | head -8; tail -2 /tmp/lab/logs/field | cut -c1-140; ls /tmp/lab/modules | wc -l; date -u