"""Paired incremental-FVE statistics from reader outputs (one position per document, so example = document).

ΔFVE(arm A over arm B) = (mean err_B - mean err_A) / denominator, with a paired bootstrap over test documents.
    python3 analyze_readers.py READERS_DIR [--pairs "sum+tail64>tail64,..."]
"""
import argparse
import glob
import json
import os

import numpy as np


def load(d, tag):
    j = json.load(open(os.path.join(d, tag + ".json")))
    return j, np.load(os.path.join(d, tag + ".err.npy"))


def tagof(arm):
    return arm.replace(":", "_").replace("+", "_").replace(">", "_to_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--name", default=None, help="explanation name: report the primary score over k and seeds")
    ap.add_argument("--examples", default=None, help="examples.jsonl: bootstrap over documents (doc_id) when several "
                                                     "test positions share a document")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    groups = None
    if args.examples:
        ex = [json.loads(l) for l in open(args.examples)]
        test_docs = [e["doc_id"] for e in ex if e["split"] == "test"]  # reader test order = id order of test rows
        uniq = {d: i for i, d in enumerate(dict.fromkeys(test_docs))}
        groups = np.array([uniq[d] for d in test_docs])

    def boot_means(diff):
        if groups is None:
            idx = rng.integers(0, len(diff), size=(args.boot, len(diff)))
            return diff[idx].mean(1)
        g = groups.max() + 1
        sums, counts = np.bincount(groups, diff, g), np.bincount(groups, minlength=g)
        pick = rng.integers(0, g, size=(args.boot, g))
        return sums[pick].sum(1) / counts[pick].sum(1)
    arms = {}
    for f in sorted(glob.glob(os.path.join(args.dir, "*.json"))):
        j = json.load(open(f))
        arms[j["arm"]] = j
    out = {"arms": {a: {"fve": round(j["fve"], 4), "fve_init": round(j["fve_init"], 4), "train_sec": j["train_sec"],
                        "n_train": j["n_train"]} for a, j in arms.items()}, "pairs": {}}
    pairs = [p.split(">") for p in args.pairs.split(",") if p]
    if not pairs:  # default: every explanation arm against its tail-only twin with the same n and seed
        for a in arms:
            if "+" in a or a.startswith("sum"):
                base = a.split("+")[1] if "+" in a else None
                if base and base in arms:
                    pairs.append([a, base])
    for a, b in pairs:
        if a not in arms or b not in arms:
            continue
        ja, ea = load(args.dir, tagof(a))
        jb, eb = load(args.dir, tagof(b))
        den = ja["denominator"]
        diff = (eb - ea) / den
        boots = boot_means(diff)
        out["pairs"][f"{a} over {b}"] = {"delta_fve": round(float(diff.mean()), 4),
                                         "ci95": [round(float(np.quantile(boots, .025)), 4), round(float(np.quantile(boots, .975)), 4)],
                                         "frac_docs_improved": round(float((diff > 0).mean()), 3)}
    if args.name:
        diffs, per = [], {}
        for a in arms:
            head = a.split(":")[0]
            if not head.startswith(args.name + "+tail"):
                continue
            base = a.replace(args.name + "+", "", 1)
            if base not in arms:
                continue
            ja, ea = load(args.dir, tagof(a))
            _, eb = load(args.dir, tagof(base))
            d = (eb - ea) / ja["denominator"]
            diffs.append(d)
            k = head.split("+tail")[1]
            per.setdefault(k, []).append(float(d.mean()))
        if diffs:
            m = np.mean(diffs, 0)
            boots = boot_means(m)
            out["score"] = {"name": args.name, "delta_fve_mean_over_k_and_seeds": round(float(m.mean()), 4),
                            "delta_fve_exact": float(m.mean()),
                            "ci95_docs": [round(float(np.quantile(boots, .025)), 4), round(float(np.quantile(boots, .975)), 4)],
                            "n_pairs": len(diffs),
                            "per_k": {k: {"mean": round(float(np.mean(v)), 4), "seed_sd": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else None,
                                          "n_seeds": len(v)} for k, v in sorted(per.items(), key=lambda x: int(x[0]))}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
