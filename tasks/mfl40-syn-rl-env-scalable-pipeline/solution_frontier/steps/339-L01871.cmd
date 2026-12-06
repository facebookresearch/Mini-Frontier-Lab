cd /tmp/lab && python3 - <<'PY'
from sample import read
from pathlib import Path
x=next(p for p in Path('cand').glob('*portable') if (p/'environment/work/FIELD_GUIDE.md').is_file());print(x); print((x/'instruction.md').read_text()[:1700]); print([str(z.relative_to(x)) for z in x.rglob('*') if z.is_file()][:65]);print('Len',len((x/'environment/work/FIELD_GUIDE.md').read_text()),len((x/'solution/portable.py').read_text()));
PY