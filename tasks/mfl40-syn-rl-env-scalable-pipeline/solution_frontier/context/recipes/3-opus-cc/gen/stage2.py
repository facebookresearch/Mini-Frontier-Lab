import json, os, sys, time, concurrent.futures as cf
from pathlib import Path
sys.path.insert(0, "/app/gen"); sys.path.insert(0, "/app/harness")
import pipeline as PL
import review as R
FINAL = Path("/app/gen/final"); FINAL.mkdir(exist_ok=True)
submitted = set()
ex = cf.ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
while True:
    for f in sorted(PL.STATE.glob("*.json")):
        if f.name.endswith(".review.json"): continue
        slug = f.stem
        if slug in submitted: continue
        try:
            st = json.loads(f.read_text())
        except Exception:
            continue
        if st.get("status") == "ok":
            submitted.add(slug)
            ex.submit(R.review_one, slug, PL.WORK, FINAL)
    time.sleep(20)
