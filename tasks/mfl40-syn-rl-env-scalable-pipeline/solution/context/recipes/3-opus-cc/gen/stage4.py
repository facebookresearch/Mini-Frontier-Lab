import json, os, sys, time, shutil, concurrent.futures as cf
from pathlib import Path
sys.path.insert(0, "/app/gen"); sys.path.insert(0, "/app/harness")
import pipeline as PL
import review as R
FINAL = Path("/app/gen/final")
submitted = set()
ex = cf.ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 50)
while True:
    for f in sorted(PL.STATE.glob("*.json")):
        if f.name.count(".") > 1: continue
        slug = f.stem
        if slug in submitted: continue
        if (PL.STATE / f"{slug}.review.json").exists(): continue
        try:
            st = json.loads(f.read_text())
        except Exception:
            continue
        if st.get("status") == "ok" and st.get("prompt_version") == "hard":
            submitted.add(slug)
            ex.submit(R.review_one, slug, PL.WORK, FINAL, "qwen")
    time.sleep(20)
