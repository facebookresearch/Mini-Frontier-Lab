"""Relevance scores for pool docs, aligned with the token files written by tokenize_pool.py (same transforms and drops).
python3 score_pool.py part[:nocode] ...  -> /app/work/tok/<name>.rel.npy (float32 score per kept doc)"""
import json, os, re, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tokenize_pool import strip_code, SPECIAL_RE, batches
from relscore import score
POOL = "/app/data/pool"; OUT = "/app/work/tok"

def work(args):
    lines, transform = args
    out = []
    for l in lines:
        t = json.loads(l)["text"]
        if transform == "nocode":
            t = strip_code(t)
        if not t.strip():
            continue
        if "<|" in t and SPECIAL_RE.search(t):
            continue
        out.append(score(t)[0])
    return np.asarray(out, np.float32)

if __name__ == "__main__":
    with Pool(int(os.environ.get("WORKERS", "150"))) as pool:
        for spec in sys.argv[1:]:
            pid, _, transform = spec.partition(":")
            name = pid + (f"__{transform}" if transform else "")
            t0 = time.time()
            sc = np.concatenate(list(pool.imap(work, batches(os.path.join(POOL, pid, "part-00000.jsonl"), transform, bs=500), chunksize=1)))
            idx = np.load(os.path.join(OUT, name + ".idx.npy"))
            assert len(sc) == len(idx) - 1, (name, len(sc), len(idx) - 1)
            np.save(os.path.join(OUT, name + ".rel.npy"), sc)
            print(json.dumps({"name": name, "docs": int(len(sc)), "pct": [round(float(x), 2) for x in np.percentile(sc, [10, 25, 50, 75, 90, 97])], "seconds": round(time.time() - t0, 1)}), flush=True)
