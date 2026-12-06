sed -n '135,315p' cand/raft-checkpoint-replay/solution/solve.sh; python3 - <<'PY'
from sample import read
from pack import R
c=read(R/'cards/raft-checkpoint-replay.json',[])
for j in c:
 if 'audit' in j['steps'][0]['arguments']:print(j['name'],j['steps'][0].get('corresponding_captured_output'),j['steps'][0].keys())
PY