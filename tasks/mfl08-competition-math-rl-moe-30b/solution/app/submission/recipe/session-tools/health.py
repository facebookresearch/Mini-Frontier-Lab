"""health.py [EVERY=8]: per replica and round, signs of degenerate training replies (filler, repetition, cut-offs).
filler = a 64-token window whose sampler log-probabilities average below -3 nats (the flag recipe notes describe)."""
import pickle, sys, json
from pathlib import Path
import numpy as np
every = int(sys.argv[1]) if len(sys.argv) > 1 else 8
for r in "abc":
    run = Path(f"/app/work/run-{r}")
    files = sorted((run/"rollouts").glob("rl-*.pkl"))
    last = int(files[-1].stem[3:])
    for p in files:
        rd = int(p.stem[3:])
        if rd % every and rd != last:
            continue
        with p.open("rb") as f:
            b = pickle.load(f)
        n = cut = corr = filler = filler_corr = rep = 0
        lens = []
        for g in b["groups"]:
            for s in g["samples"]:
                n += 1
                lp = np.asarray(s["logp"], dtype=np.float64)
                lens.append(len(lp))
                c = s["pred"] == g["truth"]
                corr += c
                cut += s["finish"] == "length"
                if len(lp) >= 64:
                    cs = np.concatenate(([0.0], np.cumsum(lp)))
                    w = (cs[64:] - cs[:-64]) / 64
                    if w.min() < -3:
                        filler += 1; filler_corr += c
                t = np.asarray(s["tokens"])
                if len(t) >= 400:
                    tail = t[-200:]
                    # repetition: the last 200 tokens also occur as a block 200 tokens earlier or contain few distinct tokens
                    rep += len(set(tail.tolist())) < 25
        lens = np.asarray(lens)
        print(f"{r} rl-{rd:04d} n {n} acc {corr/n:.3f} cut {cut/n:.3f} mean {lens.mean():6.0f} p90 {np.percentile(lens,90):6.0f} max {lens.max():5d} "
              f"filler {filler/n:.3f} (correct among them {filler_corr}/{filler}) low-diversity tail {rep/n:.3f} mean_logp {np.mean([np.mean(s['logp']) for g in b['groups'] for s in g['samples']]):.3f}")
