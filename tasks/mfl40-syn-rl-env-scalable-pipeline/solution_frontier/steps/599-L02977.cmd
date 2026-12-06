cat /var/log/rsi/research/EVIDENCE.md | rg 'Actual integrated|missing-result|other' | head -3; tail -n 5 logs/transfer; rg -n 'step|label' /tmp/lab/cand/raft-checkpoint-replay/tests/test.sh | head
python3 - <<'PY'
from pathlib import Path as P
from sample import read
for f in P('repo-drafts').glob('*/increment.py'):
 j=f.read_text()
 if "if __name__" in j:print(f.parent.name,end='  ')
PY