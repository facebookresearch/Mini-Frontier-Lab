"""Split generation files into rows on public dev questions (-> gen/<out>_dev.jsonl, may be sent to the judge) and rows on
Muse-written synthetic questions (-> gen/<out>_syn.jsonl, never sent to the judge)."""
import json, sys
from pathlib import Path
out, ids = sys.argv[1], sys.argv[2].split(",")
dev, syn = [], []
for i in ids:
    p = Path(f"/app/work/gen/{i}.jsonl")
    if not p.exists():
        print("missing", i)
        continue
    for l in open(p):
        r = json.loads(l)
        (dev if (r.get("source_id") or "").startswith("se:") else syn).append(l if l.endswith("\n") else l + "\n")
open(f"/app/work/gen/{out}_dev.jsonl", "w").writelines(dev)
open(f"/app/work/gen/{out}_syn.jsonl", "w").writelines(syn)
print(out, "dev", len(dev), "syn", len(syn))
