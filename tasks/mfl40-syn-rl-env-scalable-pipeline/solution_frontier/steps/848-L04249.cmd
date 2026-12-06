python3 - <<'PY'
from pathlib import Path
base=next(iter(Path('tmp').glob('copies-*/check_results/legacy-rational*')),None)
if base:
 for p in sorted(base.rglob('reward.txt')):print(p.relative_to(base),p.read_text().strip())
PY
python3 -m py_compile *.py 2>/tmp/lab/logs/final-compile-errors || true
wc -c logs/final-compile-errors
head -3 logs/final-compile-errors