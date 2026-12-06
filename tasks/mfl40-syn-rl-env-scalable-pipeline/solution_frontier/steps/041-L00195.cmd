python3 - <<'PY'
import json,collections,pathlib
r=pathlib.Path('/tmp/lab');print(collections.Counter(json.loads(p.read_text())['fam'] for p in (r/'work').glob('*.info')));print((r/'logs/curate').read_text()[-200:]);print([p.read_text().splitlines()[0][:100] for p in (r/'qa').glob('*')][:2])
PY
curl -s http://127.0.0.1:8001/metrics | rg '^vllm:num_requests_running' | head