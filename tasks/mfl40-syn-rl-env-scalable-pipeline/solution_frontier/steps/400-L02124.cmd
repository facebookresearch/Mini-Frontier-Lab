cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from sample import read
from collections import Counter
st=[read(p) for p in Path('stats').glob('*.json')];print('archive source',Counter(x.get('source_method','full-ticket') for x in st if x.get('fam')=='archive'));print('pool docs',Counter(bool(x.get('archive_docs')) for x in st if x.get('fam')=='archive'));print('extended',sum(bool(x.get('extended')) for x in st));print('near reviewed',len(list(Path('near').glob('*.json'))));print('manual code proposals',len(list(Path('manual-codefix').glob('*/*/proposal.json'))))
print('stress-qa',[(p.stem,read(p).get('ok')) for p in Path('audit2').glob('*at-scale*.json')]);print('archive selector',sum(1 for p in Path('/app/output/tasks').iterdir() if 'portable' in p.name))
PY