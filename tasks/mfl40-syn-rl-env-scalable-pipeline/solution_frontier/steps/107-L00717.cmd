cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
import collections
p=Path('manual');print('raw/progress',len(list((p/'raw').iterdir())),len(list((p/'progress').glob('*.error'))))
for f in list((p/'progress').glob('*.error'))[:8]:
 lines=[l.strip()[:150] for l in f.read_text().splitlines() if l.startswith(('SyntaxError','ValueError','AssertionError','RuntimeError','sqlite3.','KeyError','AttributeError','TypeError','FileNotFoundError','NameError'))];print(f.stem,lines[:2])
PY
ls /tmp/lab/modules | wc -l; tail -n 2 /tmp/lab/logs/manual | cut -c1-90; cat /tmp/lab/raw/kerning-pair-orthogonal-projection.txt | head -4 | cut -c1-150