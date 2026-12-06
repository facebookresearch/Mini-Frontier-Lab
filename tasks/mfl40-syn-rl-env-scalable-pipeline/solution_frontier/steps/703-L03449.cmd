sed -n '225,263p' cand/raft-checkpoint-replay/solution/solve.sh; sed -n '16,30p' manual_codefix.py; python3 - <<'PY'
from sample import read
from pack import R
cs=read(R/'cards/raft-checkpoint-replay.json',[])
for j in cs:
 if 'audit' in j['steps'][0]['arguments']:print(j['name'],j['steps'][0]['corresponding_captured_observations'])
print(cs[12]['initial_files'])
PY