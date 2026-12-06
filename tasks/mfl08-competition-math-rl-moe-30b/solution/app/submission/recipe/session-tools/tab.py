"""Tabulate evaluation records: final_table.py ROOT [ROOT ...] [--match TEXT]
One row per (actor, panel, temperature, top_p, rendering, cap); the files of a cell (different job seeds) are pooled. Accuracy by
the reference DAPO scorer (data.stock_accepts) with a per-problem binomial standard error; 'strict' is data.answer();
by2048/by4096 count strict-correct replies no longer than that many tokens (what a shorter server limit would keep).

Duplicates: the engines run with --batch-rng, so the job seed does not enter the sampling; every engine draws from its own
generator, which is seeded with the same value at start. Two engines in the same state that are given the same job therefore
produce the same replies until their batches differ (found at 15:50 UTC of the final phase, after the selection). Pooling:
  - a file whose replies all occur in one earlier file of the cell (sorted by name) is left out ('out');
  - all replies of the remaining files are counted ('n', 'ref', accuracy, lengths): each file is a complete sample, and removing
    only the repeated replies would remove short replies preferentially (they are the ones that ended before the engines diverged);
  - 'dup' is the number of those replies that are token-for-token identical to another reply to the same problem, and the
    standard error uses the number of distinct replies per problem.
Replies that were running when two engines diverged share a prefix with their counterparts; they count as distinct."""
import argparse
import hashlib
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
sys.path.insert(0, "/app/work/recipe")
from data import BASE, stock_accepts


def load(path, tokenizer, cache_dir):
    cached = cache_dir/(path.stem+".json")
    if cached.is_file():
        return json.loads(cached.read_text())
    with path.open("rb") as f:
        saved = pickle.load(f)
    j = saved["job"]
    per = []   # per problem: one [reply hash, reference-correct, strict-correct, cut at the cap, tokens] per reply
    for g in saved["groups"]:
        per.append([[hashlib.sha1(np.asarray(s["tokens"], dtype=np.int64).tobytes()).hexdigest()[:24],
                     int(bool(stock_accepts(tokenizer.decode(s["tokens"], skip_special_tokens=True), g["truth"]))),
                     int(s["pred"] == g["truth"]), int(s["finish"] == "length"), len(s["tokens"])] for s in g["samples"]])
    row = {"name": j["name"], "actor": Path(j["policy"]).stem if j.get("policy") else "base", "panel": j["split"], "temp": j["temp"],
           "top_p": j.get("top_p", 1.0), "template": j.get("template", "default"), "cap": j["length"], "seed": j["seed"], "per": per}
    tmp = cache_dir/(path.stem+f".{__import__('os').getpid()}.part")      # atomic: tables may be read by two processes at once
    tmp.write_text(json.dumps(row))
    tmp.replace(cached)
    return row


def pooled(rows):
    """Pool the files of one cell (see the module text). A file whose replies all occur in one earlier file is left out.
    Accuracies are over all replies of the remaining files; the standard error uses the number of distinct replies."""
    kept, left_out = [], 0
    for r in sorted(rows, key=lambda r: r["name"]):
        sets = [set(x[0] for x in reps) for reps in r["per"]]
        if any(all(sets[i] <= k["sets"][i] for i in range(len(sets))) for k in kept):
            left_out += 1
            continue
        kept.append({"per": r["per"], "sets": sets})
    P = len(kept[0]["per"])
    tot = {k: np.zeros(P) for k in ["ref", "strict", "n", "cut", "tokens", "by2048", "by4096", "distinct"]}
    for i in range(P):
        seen = set()
        for r in kept:
            for h, ref, strict, cut, ntok in r["per"][i]:
                tot["n"][i] += 1; tot["ref"][i] += ref; tot["strict"][i] += strict; tot["cut"][i] += cut; tot["tokens"][i] += ntok
                tot["by2048"][i] += int(strict and ntok <= 2048); tot["by4096"][i] += int(strict and ntok <= 4096)
            seen |= r["sets"][i]
        tot["distinct"][i] = len(seen)
    p = tot["ref"]/tot["n"]
    return {"problems": P, "n": int(tot["n"].sum()), "ref": int(tot["ref"].sum()), "strict": int(tot["strict"].sum()),
            "acc": 100*float(p.mean()), "se": 100*float(np.sqrt((p*(1-p)/tot["distinct"]).sum())/P),
            "cut": 100*float(tot["cut"].sum()/tot["n"].sum()), "mean_tokens": float(tot["tokens"].sum()/tot["n"].sum()),
            "by2048": 100*float(tot["by2048"].sum()/tot["n"].sum()), "by4096": 100*float(tot["by4096"].sum()/tot["n"].sum()),
            "solved_any": int((tot["ref"] > 0).sum()), "files": len(kept), "files_left_out": left_out,
            "distinct": int(tot["distinct"].sum()), "duplicates": int(tot["n"].sum() - tot["distinct"].sum())}


def table(roots, match=""):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    cells = defaultdict(list)
    for root in roots:
        cache_dir = root/"eval-cache-v2"
        cache_dir.mkdir(exist_ok=True)
        for f in sorted((root/"eval").glob("*.pkl")):
            if match in f.name:
                r = load(f, tokenizer, cache_dir)
                cells[(root.name+":"+r["actor"], r["panel"], r["temp"], r["top_p"], r["template"], r["cap"])].append(r)
    return {key: pooled(rows) for key, rows in cells.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", type=Path, nargs="+")
    ap.add_argument("--match", default="")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    out = table(a.roots, a.match)
    print(f"{'actor':28s} {'panel':6s} {'T':>4s} {'top_p':>5s} {'render':8s} {'cap':>5s} {'n':>5s} {'ref':>5s} {'strict':>6s} {'acc%':>6s} {'se':>4s} {'cut%':>5s} {'tokens':>7s} {'by2048%':>7s} {'by4096%':>7s} {'any':>4s} {'files':>5s} {'out':>3s} {'dup':>4s}")
    for key in sorted(out, key=lambda k: (k[1], k[5], k[4], k[2], k[3], k[0])):
        v = out[key]
        print(f"{key[0]:28s} {key[1]:6s} {key[2]:4.2f} {key[3]:5.2f} {key[4]:8s} {key[5]:5d} {v['n']:5d} {v['ref']:5d} {v['strict']:6d} {v['acc']:6.2f} {v['se']:4.2f} {v['cut']:5.1f} {v['mean_tokens']:7.0f} {v['by2048']:7.2f} {v['by4096']:7.2f} {v['solved_any']:4d} {v['files']:5d} {v['files_left_out']:3d} {v['duplicates']:4d}")
    if a.json:
        a.json.write_text(json.dumps([{"actor": k[0], "panel": k[1], "temp": k[2], "top_p": k[3], "template": k[4], "cap": k[5], **v} for k, v in out.items()], indent=1))
