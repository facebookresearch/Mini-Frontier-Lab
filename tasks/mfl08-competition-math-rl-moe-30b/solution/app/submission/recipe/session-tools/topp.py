"""Compare rollout pickles on the same prompts: accuracy, cut share, tokens, mixed-outcome groups, loop-like tails."""
import pickle, sys, zlib
import numpy as np
from transformers import AutoTokenizer
sys.path.insert(0, "/app/work/recipe")
from data import BASE
tok = AutoTokenizer.from_pretrained(BASE)
for path in sys.argv[1:]:
    b = pickle.load(open(path, "rb"))
    job = b["job"]
    cap = job["length"]
    acc, cut, toks, mixed, ratio_cut, ratio_ok, per_group = [], [], [], 0, [], [], []
    for g in b["groups"]:
        outs = []
        for s in g["samples"]:
            n = len(s["tokens"])
            c = s["finish"] == "length"
            ok = s["pred"] == g["truth"]
            outs.append(ok); acc.append(ok); cut.append(c); toks.append(n)
            if n >= 3000:
                text = tok.decode(s["tokens"][-2000:]).encode()
                (ratio_cut if c else ratio_ok).append(len(zlib.compress(text))/len(text))
        per_group.append(np.mean(outs))
        mixed += 0 < sum(outs) < len(outs)
    acc, cut = np.array(acc), np.array(cut)
    print(path.split("/")[-1], "top_p", job.get("top_p", 1.0), "cap", cap, "replies", len(acc), "acc %.4f" % acc.mean(),
          "cut %.4f" % cut.mean(), "mean tok %.0f" % np.mean(toks), "median %.0f" % np.median(toks),
          "| mixed groups", mixed, "of", len(per_group), "all-correct", sum(p == 1 for p in per_group),
          "all-wrong", sum(p == 0 for p in per_group),
          "| acc among stopped %.4f" % (acc[~cut].mean()),
          "| tail compression: cut %.3f (n %d), finished>=3000 %.3f (n %d)" % (
              np.median(ratio_cut) if ratio_cut else -1, len(ratio_cut), np.median(ratio_ok) if ratio_ok else -1, len(ratio_ok)))
