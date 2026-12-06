python3 - <<'PY'
from sample import stats
from select_rules import scores
for a in scores(stats()):
 if a[4] in {'raft-checkpoint-replay','difference-cursors','step-ratio-optimizer','circular-extent-salvage','tile-contours','gcode-fixture-origin'}:print(a[1],a[4],round(a[0],3),a[8])
PY