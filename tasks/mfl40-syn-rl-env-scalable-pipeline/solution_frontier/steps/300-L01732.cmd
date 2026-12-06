head -15 /tmp/lab/logs/special-repair | tail -4; tail -6 logs/learner-triage; ls -U /app/output/tasks | wc -l; python3 - <<'PY'
from sample import *
from collections import Counter
print(Counter(read(f).get('decision') for f in (R/'resolution').glob('*/*-spec2.json')))
PY