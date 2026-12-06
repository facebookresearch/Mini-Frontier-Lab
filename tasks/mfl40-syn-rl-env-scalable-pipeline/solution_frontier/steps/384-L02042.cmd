cd /tmp/lab && rg -n 'def truncate_from|start =|def append_entry|def term_at|def entry_at' cand/raft-checkpoint-replay/solution/solve.sh -A10
python3 - <<'PY'
from pathlib import Path
from sample import read
n='raft-checkpoint-replay'
for k in read(Path('cards')/(n+'.json'),[]):
 if k['name']=='truncation_conflict':print(k)
PY
cat /tmp/lab/logs/demo-fix | tail -10; tail -2 /tmp/lab/logs/release-review2