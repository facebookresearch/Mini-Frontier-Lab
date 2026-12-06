touch SPLIT_STOP SYNTH_STOP CAMPAIGN_STOP MIXED_STOP LONGPLAN_STOP STRESS_STOP MOD_STOP EXTRA_STOP SQLVM_STOP SCAN_STOP CPARSE_STOP REPOAUTHOR_STOP BLIND_STOP BANK_STOP MORE_CHECKS_STOP FIELDREPAIR_STOP FIELDFAC_STOP
python3 - <<'PY'
from pack import R
from sample import read,stats
from collections import Counter
from pathlib import Path
print('repo',len([1 for f in (R/'stats').glob('*.json') if read(f).get('fam')=='repo']),'source',len(list((R/'legacy_write').glob('*/program.py'))));print('auth outcomes',Counter(v for l in stats().values() for _,v in l));print('hi',[(n,Path('/app/output/tasks',n).is_dir()) for n in ['raft-checkpoint-replay','difference-cursors-release-repair','step-ratio-optimizer-sqlview']]);print('diag',len(list((R/'diagnostic-crosswalk').glob('*/*/matches.json'))));print('oldcheck',[(p.parent.name,read(p).get('ok')) for p in (R/'old-compat').glob('*/*.json')]);print('selection count',len(list(Path('/app/output/tasks').iterdir())))
PY
cat /tmp/lab/logs/prior-release | tail -5; cat /tmp/lab/logs/profile-restore | tail -2