cd /tmp/lab && python3 - <<'PY'
from sample import read,stats
from pathlib import Path
from collections import Counter
for d in ['synth-pack','campaign-auth','campaign-pack','control-baselines','repo-author','repo-pack','demo-fix2','microcohort3','replica-sample3','manual-codefix','failure-study','witness']:
 print(d,(Path('logs')/d).read_text()[-158:])
d=stats();print('attempt totals',Counter(v for vs in d.values() for k,v in vs),'dups',sum(len(v)-len(set(k for k,s in v)) for v in d.values()))
print('rollout panel',Counter(x.get('group',x.get('fam')) for x in read(Path('panel.json')).values()))
print('actual archive reject candidates',sum(read(f).get('ok') is False for f in Path('portqa').glob('*.json')))
print('current groups',Counter(read(f).get('fam') for f in Path('stats').glob('*.json')).most_common(9))
PY
ps -C python3 -o pid,cmd | rg 'synth_pack.py|admit.py|archive_docs.py' | head -5