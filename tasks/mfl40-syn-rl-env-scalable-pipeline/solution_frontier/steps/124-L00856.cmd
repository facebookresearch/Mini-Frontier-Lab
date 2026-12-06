cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
import json
for f in Path('work').glob('*.info'):
 if json.loads(f.read_text())['fam']=='jq':
  p=Path('err')/(f.stem+'.txt');print(f.stem, [l[:130] for l in p.read_text().splitlines() if l.startswith(('TypeError:','ValueError:','KeyError:','RuntimeError:','SyntaxError:','AssertionError:'))][-3:] if p.exists() else 'pending')
  if len(f.stem)==0:break
PY