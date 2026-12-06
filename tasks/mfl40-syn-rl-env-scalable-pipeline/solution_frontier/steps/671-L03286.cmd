python3 - <<'PY'
from pack import R
from sample import read
from collections import Counter
jj=[read(q) for q in (R/'partial-replay').glob('*/*/*.json')];print(Counter((j.get('family'),j['state']) for j in jj if j['state']!='no_self_contained_file'));print(sorted((j['family'],j['task'],j.get('size')) for j in jj if j['state']=='passes_exact_original_verifier')[:50]);print('native verified',[(p.parent.name,read(p).get('records'),read(p).get('matching')) for p in (R/'lineage').glob('*/*.json') if 'records' in read(p)][:10]);print('repo',[(p.stem,read(p).get('extended'),read(p).get('confirmed_handoffs')) for p in (R/'stats').glob('*.json') if read(p).get('fam')=='repo']);print('fieldprofiles',len(list((R/'field-profiles').glob('*/qualified.json'))));
PY
ls -lt logs | head -10; tail -6 logs/raw-device-scope; cat logs/repo-guardfix