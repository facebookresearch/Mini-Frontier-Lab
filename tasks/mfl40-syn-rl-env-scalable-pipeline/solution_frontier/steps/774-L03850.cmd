python3 - <<'PY'
from pathlib import Path
from collections import Counter
from sample import read
O=Path('/app/output/tasks'); names=sorted(x.name for x in O.iterdir());print(len(names));print('\n'.join(names));
PY