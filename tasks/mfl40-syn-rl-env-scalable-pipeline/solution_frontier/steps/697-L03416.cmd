python3 - <<'PY'
from sample import read
from pack import R
from select_rules import qverdict
for n in ['raft-checkpoint-replay','gcode-fixture-origin','difference-cursors-release-repair']:
 s=read(R/'stats'/(n+'.json'));h=s['hash'];print(n,h,'selected',__import__('pathlib').Path('/app/output/tasks',n).exists());print([(d,j.get('ok'),str(j.get('issues',''))[:950]) for d in ['adm','qa','confirm','spec2','audit2','portqa','crossqa','demorun'] for j in [read(R/d/(n+'.json'))] if j.get('hash')==h]);print('recent resolution',[(p.name,read(p).get('decision'),str(read(p).get('why',''))[:400]) for p in (R/'resolution'/n).glob(h+'*')]);print('meta',s.get('oracle_repairs'))
PY
cat /tmp/lab/cand/raft-checkpoint-replay/instruction.md | head -66