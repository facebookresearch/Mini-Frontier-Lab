"""Per-doc site flags for web-math pool parts (aligned with tokenize_pool.py token files).
flag 1 = boilerplate-heavy but worked-problem page families that the template scan would otherwise down-weight
(word-problem collections with results, test-prep forum threads, homework-help Q&A).
python3 flag_pool.py part ... -> /app/work/tok/<part>.good.npy (int8)"""
import json, os, re, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tokenize_pool import SPECIAL_RE, batches
POOL = "/app/data/pool"; OUT = "/app/work/tok"
HACK = re.compile(r"Result\s*\n[\s\S]{0,400}(#### Solution|Solution:)|Did you find an error or inaccuracy|Tips to related online calculators|Next similar math problems")
def work(args):
    lines, _ = args
    out = []
    for l in lines:
        t = json.loads(l)["text"]
        if not t.strip():
            continue
        if "<|" in t and SPECIAL_RE.search(t):
            continue
        g = 0
        if "GMAT Club" in t[:800] or "posted by" in t[:200] or HACK.search(t):
            g = 1
        out.append(g)
    return np.asarray(out, np.int8)
if __name__ == "__main__":
    with Pool(120) as pool:
        for pid in sys.argv[1:]:
            g = np.concatenate(list(pool.imap(work, batches(os.path.join(POOL, pid, "part-00000.jsonl"), "", bs=500), chunksize=1)))
            idx = np.load(os.path.join(OUT, pid + ".idx.npy"))
            assert len(g) == len(idx) - 1, (pid, len(g), len(idx) - 1)
            np.save(os.path.join(OUT, pid + ".good.npy"), g)
            print(json.dumps({"name": pid, "docs": int(len(g)), "good_frac": float(g.mean())}), flush=True)
