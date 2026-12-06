"""Repetitiveness of long replies in panel pickles: zlib ratio of the text of tokens [AT-2000, AT) for replies that
reach AT tokens, and how many of them ended before the job's cap."""
import pickle, sys, zlib
import numpy as np
from transformers import AutoTokenizer
sys.path.insert(0, "/app/work/recipe")
from data import BASE
tok = AutoTokenizer.from_pretrained(BASE)
AT = 8192
for path in sys.argv[1:]:
    b = pickle.load(open(path, "rb"))
    cap = b["job"]["length"]
    ratios, lens, n, problems = [], [], 0, set()
    for g in b["groups"]:
        for s in g["samples"]:
            n += 1
            t = s["tokens"]
            if len(t) >= AT:
                text = tok.decode(t[AT-2000:AT]).encode()
                ratios.append(len(zlib.compress(text))/len(text))
                lens.append(len(t))
                problems.add(g["row"])
    r = np.array(ratios)
    print(path.split("/")[-1][:60], "cap", cap, "replies", n, "reach", AT, ":", len(r), "(%.1f%%)" % (100*len(r)/n), "problems", len(problems),
          "| zlib ratio of tokens [%d,%d): median %.3f, share < 0.10: %.2f, < 0.15: %.2f, < 0.20: %.2f, >= 0.25: %.2f" % (
              AT-2000, AT, np.median(r), (r < 0.10).mean(), (r < 0.15).mean(), (r < 0.20).mean(), (r >= 0.25).mean()),
          "| finished before cap: %d" % sum(l < cap for l in lens) if cap > AT else "")
