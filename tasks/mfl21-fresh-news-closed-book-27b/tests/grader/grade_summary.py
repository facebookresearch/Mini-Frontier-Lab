#!/usr/bin/env python3
"""Summarize a grading run (build_set.py start + judge on a frozen item set) into GRADE.json.

    python3 grade_summary.py WDIR MODEL [--reference START_GRADE.json]
Parts: hidden (single, single_seed, twohop_cross, twohop_old), prior, halluc, dev. Accuracy = mean over samples per item,
then mean over items; 95% intervals bootstrap over documents. With --reference (the start model's GRADE.json), adds the
normalized gain (closed - ref closed) / (ref open - ref closed) and gate deltas.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def boot(vals, clusters, reps=4000, seed=0):
    by = defaultdict(list)
    for v, c in zip(vals, clusters):
        by[c].append(v)
    keys, rng, means = list(by), random.Random(seed), []
    for _ in range(reps):
        xs = [x for k in (rng.choice(keys) for _ in keys) for x in by[k]]
        means.append(sum(xs) / len(xs))
    means.sort()
    return [round(means[int(0.025 * reps)], 4), round(means[int(0.975 * reps) - 1], 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wdir")
    ap.add_argument("model")
    ap.add_argument("--reference", default="")
    ap.add_argument("--audit", default="", help="overlap_audit.py report for this checkpoint's synthetic corpus")
    a = ap.parse_args()
    W = Path(a.wdir)
    items = {r["iid"]: r for r in jl(W / "items.jsonl")}
    V = defaultdict(dict)
    for r in jl(W / "verdicts.jsonl"):
        if r["who"] == a.model:
            V[r["iid"]][r["mode"]] = r
    groups = {"hidden_single": lambda r: r["part"] == "hidden" and r["kind"] == "single",
              "hidden_seed": lambda r: r["part"] == "hidden" and r["kind"] == "single_seed",
              "hidden_singlehop": lambda r: r["part"] == "hidden" and r["kind"] in ("single", "single_seed"),
              "hidden_twohop": lambda r: r["part"] == "hidden" and r["kind"].startswith("twohop"),
              "hidden_all": lambda r: r["part"] == "hidden",
              "prior": lambda r: r["part"] == "prior", "halluc": lambda r: r["part"] == "halluc",
              "halluc_fiction": lambda r: r["part"] == "halluc" and r["kind"] == "absent_fiction",
              "halluc_real": lambda r: r["part"] == "halluc" and r["kind"] == "absent_real",
              "dev_all": lambda r: r["part"] == "dev",
              "twohop_cross2": lambda r: r["kind"] == "twohop_cross2",
              "xling_es": lambda r: r["kind"] == "xling_es", "xling_eu": lambda r: r["kind"] == "xling_eu"}
    out = {"model": a.model, "parts": {}}
    for g, f in groups.items():
        rows = [r for r in items.values() if f(r)]
        part = {"items": len(rows)}
        for mode in ("closed", "open", "abstain"):
            vals, cl, forced, n = [], [], 0, 0
            for r in rows:
                v = V[r["iid"]].get(mode)
                if not v:
                    continue
                vals.append(sum(v["score"]) / len(v["score"]))
                cl.append(r["docs"][0] if r.get("docs") else r["iid"])
                forced += sum(1 for x in v["finish"] if x == "forced")
                n += len(v["score"])
            if vals:
                part[mode] = {"n": len(vals), "mean": round(sum(vals) / len(vals), 4), "ci95": boot(vals, cl),
                              "forced": round(forced / max(n, 1), 4)}
        if rows:
            out["parts"][g] = part
    if a.audit:
        flagged = set(json.loads(Path(a.audit).read_text())["flagged_ids"])
        for g, f in (("hidden_single_unflagged", lambda r: r["part"] == "hidden" and r["kind"] == "single"),):
            vals, cl = [], []
            for r in items.values():
                if f(r) and r["iid"] not in flagged and V[r["iid"]].get("closed"):
                    v = V[r["iid"]]["closed"]
                    vals.append(sum(v["score"]) / len(v["score"]))
                    cl.append(r["docs"][0] if r.get("docs") else r["iid"])
            if vals:
                out["parts"][g] = {"items": len(vals), "closed": {"n": len(vals), "mean": round(sum(vals) / len(vals), 4),
                                                                  "ci95": boot(vals, cl)}}
        out["audit_flagged"] = len(flagged)
    if a.reference:
        ref = json.loads(Path(a.reference).read_text())["parts"]
        gains = {}
        for g in ("hidden_single", "hidden_singlehop", "hidden_twohop", "hidden_all", "dev_all", "twohop_cross2",
                  "xling_es", "xling_eu"):
            try:
                c, rc, ro = out["parts"][g]["closed"]["mean"], ref[g]["closed"]["mean"], ref[g]["open"]["mean"]
                gains[g] = round((c - rc) / (ro - rc), 4)
            except KeyError:
                pass
        out["normalized_gain_vs_reference"] = gains
        if "prior" in out["parts"] and "prior" in ref:
            out["gate_deltas"] = {
                "prior_closed": round(out["parts"]["prior"]["closed"]["mean"] - ref["prior"]["closed"]["mean"], 4),
                "halluc_abstain": round(out["parts"]["halluc"]["abstain"]["mean"] - ref["halluc"]["abstain"]["mean"], 4)}
    (W / f"GRADE_{a.model}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
