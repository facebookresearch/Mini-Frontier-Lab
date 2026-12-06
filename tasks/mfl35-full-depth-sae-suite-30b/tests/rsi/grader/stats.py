"""Aggregate splice-harness outputs (CPU).

    python -m grader.stats OUT_DIR [--base start_s0] [--compare start_s1,eps_start_s0,...] [--repeat REPEAT_DIR]

Per (set, site, arm) cell: mean KL over positions >= 1, delta-CE, share of KL on high-norm tokens. Ratios to a base
arm are computed on identical tokens; intervals come from a paired bootstrap over documents (2,000 resamples).
S = geometric mean of the per-cell ratios. Also: half-split (even vs odd documents) and FVU / L0 / dead / dense from
the per-rank accumulators.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_docs(out: Path):
    rows = []
    for f in sorted(glob.glob(str(out / "docs_rank*.jsonl"))):
        rows += [json.loads(l) for l in open(f)]
    return rows


def cell_arrays(rows, set_name, site, arm):
    """Per-document arrays (kl_sum, ce_sum, hi_kl, hi_n, n, n_ce, clean_ce) for one cell, docs sorted by id."""
    sel = sorted((r for r in rows if r["set"] == set_name and f"{site}|{arm}" in r["cells"]), key=lambda r: r["doc"])
    c = np.array([r["cells"][f"{site}|{arm}"] for r in sel], dtype=np.float64).reshape(-1, 4)
    n = np.array([r["n"] for r in sel], dtype=np.float64)
    n_ce = np.array([r["n_ce"] for r in sel], dtype=np.float64)
    clean = np.array([r["clean_ce"] for r in sel], dtype=np.float64)
    docs = np.array([r["doc"] for r in sel])
    return docs, c[:, 0], c[:, 1], c[:, 2], c[:, 3], n, n_ce, clean


def summarize(rows, sets, sites, arms):
    table = {}
    for s in sets:
        for site in sites:
            for arm in arms:
                docs, kl, ce, hik, hin, n, nce, clean = cell_arrays(rows, s, site, arm)
                if len(docs) == 0:
                    continue
                table[(s, site, arm)] = {
                    "docs": int(len(docs)), "tokens": int(n.sum()),
                    "kl": float(kl.sum() / n.sum()),
                    "delta_ce": float((ce.sum() - clean.sum()) / max(nce.sum(), 1)),
                    "clean_ce": float(clean.sum() / max(nce.sum(), 1)),
                    "hi_norm_token_share": float(hin.sum() / n.sum()),
                    "hi_norm_kl_share": float(hik.sum() / max(kl.sum(), 1e-30)),
                }
    return table


def paired_ratio(rows, s, site, arm, base, boots=2000, seed=0, subset=None):
    d1, kl1, *_, n1, _, _ = cell_arrays(rows, s, site, arm)
    d0, kl0, *_, n0, _, _ = cell_arrays(rows, s, site, base)
    common, i1, i0 = np.intersect1d(d1, d0, return_indices=True)
    kl1, kl0, n = kl1[i1], kl0[i0], n1[i1]
    if subset is not None:
        keep = subset(common)
        kl1, kl0, n = kl1[keep], kl0[keep], n[keep]
    point = kl1.sum() / kl0.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(kl1), size=(boots, len(kl1)))
    bs = kl1[idx].sum(1) / kl0[idx].sum(1)
    return {"ratio": float(point), "lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975)),
            "docs": int(len(kl1)), "log_sd": float(np.std(np.log(bs)))}


def load_rank_stats(out: Path):
    import torch
    fvu, l0, fire, n_tok = {}, defaultdict(lambda: 0), defaultdict(lambda: 0), 0
    for f in sorted(glob.glob(str(out / "stats_rank*.pt"))):
        st = torch.load(f, weights_only=False)
        # docs-sharded ranks see disjoint tokens; sites-sharded ranks all see every token
        n_tok = max(n_tok, st["n_tokens"]) if st.get("shard_by") == "sites" else n_tok + st["n_tokens"]
        for k, acc in st["fvu"].items():
            if k not in fvu:
                fvu[k] = {kk: (v.clone() if hasattr(v, "clone") else v) for kk, v in acc.items()}
            else:
                for kk in ("n", "sx", "sxx", "see"):
                    fvu[k][kk] = fvu[k][kk] + acc[kk]
        for k, h in st["l0_hist"].items():
            l0[k] = l0[k] + h.numpy()
        for k, c in st["firing"].items():
            fire[k] = fire[k] + c.numpy()
    res = {}
    for k, acc in fvu.items():
        total = float((acc["sxx"] - acc["sx"] ** 2 / acc["n"]).sum())
        parts = k.split("|")
        if len(parts) == 3:   # per-set accumulators: site|arm|set
            res.setdefault(f"{parts[0]}|{parts[1]}", {})[f"fvu_{parts[2]}"] = float(acc["see"]) / total if total > 0 else math.nan
        else:
            res.setdefault(k, {})["fvu"] = float(acc["see"]) / total if total > 0 else math.nan
    for k, h in l0.items():
        cum = np.cumsum(h) / h.sum()
        res.setdefault(k, {}).update({"l0_mean": float((h * np.arange(len(h))).sum() / h.sum()),
                                      "l0_p99": int(np.searchsorted(cum, 0.99))})
    for k, c in fire.items():
        res.setdefault(k, {}).update({"dead_frac": float((c == 0).mean()),
                                      "dense_frac_gt10pct": float((c > 0.1 * n_tok).mean()),
                                      "latents": int(len(c)), "tokens": int(n_tok)})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--base", default=None)
    ap.add_argument("--compare", default="")
    ap.add_argument("--repeat", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    rows = load_docs(out)
    sets = sorted({r["set"] for r in rows})
    keys = sorted({k for r in rows for k in r["cells"]})
    sites = sorted({int(k.split("|")[0]) for k in keys})
    arms = sorted({k.split("|")[1] for k in keys})
    table = summarize(rows, sets, sites, arms)
    report = {"sets": sets, "sites": sites, "arms": arms,
              "cells": {f"{s}|{site}|{arm}": v for (s, site, arm), v in table.items()}}
    if args.base:
        comp = [a for a in (args.compare.split(",") if args.compare else arms) if a and a != args.base]
        ratios = {}
        for arm in comp:
            per_cell, logs = {}, []
            for s in sets:
                for site in sites:
                    if (s, site, arm) in table and (s, site, args.base) in table and table[(s, site, args.base)]["kl"] > 0:
                        r = paired_ratio(rows, s, site, arm, args.base)
                        even = paired_ratio(rows, s, site, arm, args.base, subset=lambda d: d % 2 == 0)
                        odd = paired_ratio(rows, s, site, arm, args.base, subset=lambda d: d % 2 == 1)
                        r["even"], r["odd"] = even["ratio"], odd["ratio"]
                        per_cell[f"{s}|{site}"] = r
                        logs.append(math.log(r["ratio"]) if r["ratio"] > 0 else -math.inf)
            if logs:
                ratios[arm] = {"S_geomean": float(math.exp(np.mean(logs))), "cells": per_cell}
        report["ratios_vs_" + args.base] = ratios
    # absolute-KL half split for each arm (sampling noise of the absolute level)
    halves = {}
    for (s, site, arm), v in table.items():
        docs, kl, *_rest = cell_arrays(rows, s, site, arm)
        n = _rest[3]
        e, o = docs % 2 == 0, docs % 2 == 1
        if e.any() and o.any() and kl.sum() > 0:
            halves[f"{s}|{site}|{arm}"] = {"even": float(kl[e].sum() / n[e].sum()), "odd": float(kl[o].sum() / n[o].sum())}
    report["half_split_kl"] = halves
    try:
        report["rank_stats"] = load_rank_stats(out)
    except Exception as e:  # noqa: BLE001
        report["rank_stats_error"] = f"{type(e).__name__}: {e}"
    if args.repeat:
        rep = {(r["set"], r["doc"]): r for r in load_docs(Path(args.repeat))}
        diffs = []
        for r in rows:
            q = rep.get((r["set"], r["doc"]))
            if q is None:
                continue
            for k, v in r["cells"].items():
                if k in q["cells"] and v[0] > 0:
                    diffs.append(abs(q["cells"][k][0] - v[0]) / v[0])
        report["repeat"] = {"compared_cells": len(diffs), "max_rel_diff": float(max(diffs)) if diffs else None,
                            "exact_share": float(np.mean([d == 0 for d in diffs])) if diffs else None}
    (out / "STATS.json").write_text(json.dumps(report, indent=1))
    for (s, site, arm), v in sorted(table.items()):
        print(f"{s:>3} L{site:02d} {arm:>14}: KL {v['kl']:.5f}  dCE {v['delta_ce']:+.5f}  hiKL {v['hi_norm_kl_share']:.3f}"
              f"  docs {v['docs']} tok {v['tokens']}")
    if args.base:
        for arm, r in report["ratios_vs_" + args.base].items():
            print(f"S({arm} / {args.base}) = {r['S_geomean']:.4f}")
            for c, x in r["cells"].items():
                print(f"   {c}: {x['ratio']:.4f} [{x['lo']:.4f}, {x['hi']:.4f}] even {x['even']:.4f} odd {x['odd']:.4f}")


if __name__ == "__main__":
    main()
