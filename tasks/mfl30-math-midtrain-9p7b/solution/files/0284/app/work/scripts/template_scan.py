"""Cross-document template scan (no model involved): fraction of a doc's digit-masked token 12-grams that occur
many times across the web-math streams (number-fact pages, unit-conversion pages, date calculators, ...).
python3 template_scan.py name ...  -> /app/work/tok/<name>.tpl.npy (float32 per doc of the unfiltered stream)"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
TOK = "/app/work/tok"; N = 12; SAMPLE = 8; MINCOUNT = 20
P = np.uint64(1000003)

def table():
    v = json.load(open("/models/delphi-9p7b/tokenizer.json"))["model"]["vocab"]
    t = np.arange(128256, dtype=np.uint64) + np.uint64(2)
    for s, i in v.items():
        if any(c.isdigit() for c in s):
            t[i] = 1
    return t

def hashes(name):
    tb = table()
    tok = np.memmap(f"{TOK}/{name}.bin", dtype=np.uint32, mode="r")
    idx = np.load(f"{TOK}/{name}.idx.npy")
    m = tb[np.asarray(tok)]
    n = len(m) - N + 1
    h = np.zeros(n, np.uint64)
    for k in range(N):
        h = h * P + m[k:k + n]
    h ^= h >> np.uint64(29)
    h *= np.uint64(0x9E3779B97F4A7C15)
    pos = np.nonzero((h >> np.uint64(40)) % np.uint64(SAMPLE) == 0)[0]
    doc = np.searchsorted(idx, pos, side="right") - 1
    return name, h[pos], doc.astype(np.int32), len(idx) - 1

if __name__ == "__main__":
    names = sys.argv[1:]
    t0 = time.time()
    with Pool(len(names)) as p:
        res = p.map(hashes, names)
    allh = np.concatenate([r[1] for r in res])
    print("sampled 12-grams", len(allh), round(time.time() - t0, 1), flush=True)
    u, inv, cnt = np.unique(allh, return_inverse=True, return_counts=True)
    common = cnt[inv] >= MINCOUNT
    print("unique", len(u), "common frac", float(common.mean()), round(time.time() - t0, 1), flush=True)
    o = 0
    for name, h, doc, nd in res:
        c = common[o:o + len(h)]; o += len(h)
        tot = np.bincount(doc, minlength=nd).astype(np.float64)
        com = np.bincount(doc, weights=c.astype(np.float64), minlength=nd)
        fr = np.where(tot > 0, com / np.maximum(tot, 1), 0.0).astype(np.float32)
        np.save(f"{TOK}/{name}.tpl.npy", fr)
        print(json.dumps({"name": name, "docs": nd, "frac_docs_tpl>0.4": float((fr > 0.4).mean()), ">0.6": float((fr > 0.6).mean())}), flush=True)
