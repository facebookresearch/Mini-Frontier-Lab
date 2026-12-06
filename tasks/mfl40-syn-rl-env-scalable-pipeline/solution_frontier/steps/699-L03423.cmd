python3 - <<'PY'
from sample import read
from pack import R
for a in ['conditional-flush-pairs-field','completion-prefix-load-field','wavetable-phase-bandlimited-table-switch-at-scale']:
 print(a,[(j['seconds'],j['evidence']) for p in (R/'wrapper-proof'/a).glob('*.json') for j in [read(p)]])
n='raft-checkpoint-replay';h=read(R/'stats'/(n+'.json'))['hash'];q=read(R/'spec2'/(n+'.json'));print('issues',[(k.get('where'),str(k.get('reason'))[0:720]) for k in q.get('issues',[])]);print('resolution',read(R/'resolution'/n/(h+'-spec2.json')))
PY