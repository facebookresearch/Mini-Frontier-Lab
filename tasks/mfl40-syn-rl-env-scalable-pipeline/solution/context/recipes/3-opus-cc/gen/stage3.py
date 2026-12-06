import json, os, sys, time, shutil, concurrent.futures as cf
from pathlib import Path
sys.path.insert(0, "/app/gen"); sys.path.insert(0, "/app/harness")
import pipeline as PL
import review as R
import harden as H
FINAL = Path("/app/gen/final"); FINAL.mkdir(exist_ok=True)
NOTE = "it passed all tests quickly"

def process(slug, st):
    if st.get("prompt_version") == "hard":
        return R.review_one(slug, PL.WORK, FINAL)
    src = FINAL if (FINAL / slug).exists() else PL.WORK
    h = H.harden_one(slug, src, NOTE)
    if h.get("status") != "ok":
        return R.review_one(slug, PL.WORK, FINAL)
    return h

submitted = set()
ex = cf.ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 80)
while True:
    for f in sorted(PL.STATE.glob("*.json")):
        if f.name.count(".") > 1: continue
        slug = f.stem
        if slug in submitted: continue
        try:
            st = json.loads(f.read_text())
        except Exception:
            continue
        if st.get("status") == "ok":
            submitted.add(slug)
            ex.submit(process, slug, st)
    time.sleep(20)
