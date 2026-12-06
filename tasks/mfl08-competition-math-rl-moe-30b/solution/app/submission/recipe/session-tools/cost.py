"""Length statistics of panel pickles that matter for decoding time: mean tokens, mean squared tokens (attention cost grows
with the context), share of replies at the cap, and the accuracy split by length."""
import pickle, sys
import numpy as np
from transformers import AutoTokenizer
sys.path.insert(0, "/app/work/recipe")
from data import BASE, stock_accepts
tok = AutoTokenizer.from_pretrained(BASE)
for path in sys.argv[1:]:
    b = pickle.load(open(path, "rb"))
    cap = b["job"]["length"]
    L, ok = [], []
    for g in b["groups"]:
        for s in g["samples"]:
            L.append(len(s["tokens"]))
            ok.append(bool(stock_accepts(tok.decode(s["tokens"], skip_special_tokens=True), g["truth"])))
    L, ok = np.array(L, dtype=np.float64), np.array(ok)
    bins = [(0, 2048), (2048, 4096), (4096, 8192), (8192, 12288), (12288, cap), (cap, 10**9)] if cap > 8192 else [(0, 2048), (2048, 4096), (4096, cap), (cap, 10**9)]
    parts = []
    for lo, hi in bins:
        m = (L >= lo) & (L < hi)
        parts.append(f"[{lo},{'cap' if hi == cap else ('inf' if hi > cap else hi)}): {m.sum()} replies, {ok[m].sum()} correct")
    print(path.split("/")[-1][:62], "| cap", cap, "n", len(L), "acc %.2f%%" % (100*ok.mean()), "mean tokens %.0f" % L.mean(),
          "mean tokens^2 %.1fM" % ((L**2).mean()/1e6), "at cap %.1f%%" % (100*(L >= cap).mean()),
          "acc if cut at 8192 %.2f%%" % (100*(ok & (L < 8192)).mean()), "|", "; ".join(parts))
