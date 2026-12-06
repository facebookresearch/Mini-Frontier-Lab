"""set_ctl.py KEY JSON_VALUE [replicas=abc]: change one entry of the control files atomically (the learner re-reads them every round).
    set_ctl.py stop_after 150            set_ctl.py lr '[[1,4e-6],[65,2.8e-6],[129,2e-6]]'      set_ctl.py stop_after +2  (last finished round + 2)"""
import json, sys
from pathlib import Path
key, value = sys.argv[1], sys.argv[2]
for r in (sys.argv[3] if len(sys.argv) > 3 else "abc"):
    run = Path(f"/app/work/run-{r}")
    ctl = json.loads((run/"control.json").read_text())
    if key == "stop_after" and value.startswith("+"):
        last = json.loads((run/"rounds.jsonl").read_text().strip().splitlines()[-1])["round"]
        v = last + int(value[1:])
    else:
        v = json.loads(value)
    old = ctl.get(key)
    ctl[key] = v
    tmp = run/"control.json.part"
    tmp.write_text(json.dumps(ctl))
    tmp.replace(run/"control.json")
    print(r, key, old, "->", v)
