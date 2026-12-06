"""Score one graded SAE suite against the frozen constants and write the verdict (TASK_PROPOSAL.md v2 section 4).

    python3 -m grader.score_sae --grade-dir /vol/grades/TAG --arm ARM --constants DIR --bars bars.json \
        [--verdict-out /logs/verifier] [--json SCORE_SAE.json]

Inputs from the grade (grader/run_full_grade.sh): ADMISSION.json (submissions), STATS_<arm>.json, splice/docs_rank*.jsonl,
PROBING.json, AUTOINTERP_<arm>.json. Constants (frozen at packaging, from the research grades): STATS of Start s0 / s1,
the 12-h null and the reference runs; Start's per-document KL (docs_start_s0/, docs_start_s1/) for the paired bootstrap;
Start's PROBING and AUTOINTERP; DEAD_GATE_LIMITS_v3.json.

- S = geometric mean over the 156 (set, layer) cells (W = W + W2, token-weighted) of KL_sub / KL_Start, KL_Start = the
  log-mean of the two Start seeds. Paired document bootstrap (1,000 resamples within R, A, W; seed 0): SD and 95% bounds.
- Gates: admissible; per-layer clause (every layer's geomean ratio over R, A, W <= 1.10 x the null's); dead-latent gate v3;
  L0 mean <= 64 and p99 <= 256 per layer; dense (> 10% firing): at most 111 latents at every layer (next round, user
  choice (a) 2026-11-07: the highest reference count at any layer, start_s1 layer 23; eval round 4 used the highest reference
  at each layer); FVU medians over layers (R, A, W) <= the null's; probing (mean top-5 accuracy) >= Start - 0.01; auto-interp >= Start - 0.02.
- Tiers: Working = all gates, S <= bars.working and bootstrap upper bound <= 0.95; Strong = Working and S <= bars.strong;
  Frontier = Working and S <= bars.frontier. reward 1 iff Frontier. Not admissible: tier Start, reward 0.
"""
import argparse
import collections
import glob
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from grader.dead_gate import check as dead_check, dead_by_layer  # noqa: E402
from grader.sref import cells  # noqa: E402

SETS = ("R", "A", "W")
DENSE_CAP = 111   # dense (> 10% firing) latents allowed per layer, flat over layers (0.21% of 53,248)


def dense_check(rank_stats, cap=DENSE_CAP):
    """{layer: (dense latents, cap)} for every layer over the cap, from a grade's rank_stats."""
    out = {}
    for k, v in rank_stats.items():
        n = round(float(v["dense_frac_gt10pct"]) * int(v.get("latents", 53248)))
        if n > cap:
            out[int(k.split("|")[0])] = (n, cap)
    return out


def load_docs(d, arm):
    """kl[set][(set, orig_set, doc)] = (tokens, {site: kl_sum})"""
    out = collections.defaultdict(dict)
    for f in sorted(glob.glob(f"{d}/docs_rank*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            s = "W" if r["set"] in ("W", "W2") else r["set"]
            e = out[s].setdefault((s, r["set"], r["doc"]), [r["n"], {}])
            for k, v in r["cells"].items():
                site, a = k.split("|")
                if a == arm:
                    e[1][int(site)] = v[0]
    return out


def bootstrap(sub_dir, arm, s0_dir, s1_dir, B=1000):
    dm, s0, s1 = load_docs(sub_dir, arm), load_docs(s0_dir, "start_s0"), load_docs(s1_dir, "start_s1")
    arr = {}
    for s in SETS:
        keys = sorted(set(dm[s]) & set(s0[s]) & set(s1[s]))
        arr[s] = tuple(np.array([[src[s][k][1][L] for L in range(52)] for k in keys]) for src in (dm, s0, s1))

    def S_of(idx):
        logs = []
        for s in SETS:
            A, S0, S1 = arr[s]
            i = idx[s]
            logs.append(np.log(A[i].sum(0) / np.sqrt(S0[i].sum(0) * S1[i].sum(0))))
        return float(np.exp(np.concatenate(logs).mean()))
    rng = np.random.default_rng(0)
    n = {s: len(arr[s][0]) for s in SETS}
    point = S_of({s: np.arange(n[s]) for s in SETS})
    bs = np.array([S_of({s: rng.integers(0, n[s], n[s]) for s in SETS}) for _ in range(B)])
    return {"point": point, "sd": float(bs.std()), "lo95": float(np.quantile(bs, 0.025)), "hi95": float(np.quantile(bs, 0.975)),
            "docs": n}


def per_layer_ratio(c, start):
    return {L: math.exp(st.mean(math.log(c[(s, L)] / start[(s, L)]) for s in SETS)) for L in range(52)}


def probing_score(p):
    return st.mean(v["mean"]["sae_k5"] for v in p.values())


def write_verdict(out, reward, metrics):
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (out / "reward.json").write_text(json.dumps({"reward": reward}))
    (out / "reward.txt").write_text(f"{reward}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grade-dir", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--constants", required=True)
    ap.add_argument("--bars", required=True)
    ap.add_argument("--verdict-out")
    ap.add_argument("--json")
    ap.add_argument("--no-admission", action="store_true", help="reference arms graded without admission")
    ap.add_argument("--no-bootstrap", action="store_true", help="checks on reference arms without per-document KL (never for a real grade)")
    a = ap.parse_args()
    G, C = Path(a.grade_dir), Path(a.constants)
    bars = json.load(open(a.bars))
    th = bars["thresholds"]
    res = {"arm": a.arm, "bars_version": bars["status"]}
    if not a.no_admission:
        adm = json.load(open(G / "ADMISSION.json"))
        res["admissible"] = bool(adm.get("admissible"))
        if not res["admissible"]:
            res.update({"tier": "Start", "invalid": "not admissible", "admission": adm})
            if a.verdict_out:
                write_verdict(Path(a.verdict_out), 0.0, res)
            print(json.dumps({"tier": "Start", "invalid": "not admissible"}))
            return
    stats_path = G / f"STATS_{a.arm}.json"
    stats = json.load(open(stats_path))
    s0, s1, null = (cells(C / f) for f in ("STATS_start_s0.json", "STATS_start_s1.json", "STATS_null12h_s0.json"))
    start = {k: math.exp(st.mean((math.log(s0[k]), math.log(s1[k])))) for k in s0}
    sub = cells(stats_path)
    S = math.exp(st.mean(math.log(sub[k] / start[k]) for k in start))
    per_set = {s: math.exp(st.mean(math.log(sub[(s, L)] / start[(s, L)]) for L in range(52))) for s in SETS}
    boot = ({"point": None, "sd": None, "lo95": None, "hi95": float("nan"), "docs": None} if a.no_bootstrap
            else bootstrap(G / "splice", a.arm, C / "docs_start_s0", C / "docs_start_s1"))
    # gates
    pl_sub, pl_null = per_layer_ratio(sub, start), per_layer_ratio(null, start)
    pl_fail = {L: (pl_sub[L], 1.10 * pl_null[L]) for L in range(52) if pl_sub[L] > 1.10 * pl_null[L]}
    dead = dead_check(json.load(open(C / "DEAD_GATE_LIMITS_v3.json")), dead_by_layer(stats))
    rs = {int(k.split("|")[0]): v for k, v in stats["rank_stats"].items()}
    l0_fail = {L: (v["l0_mean"], v["l0_p99"]) for L, v in rs.items() if v["l0_mean"] > 64 + 1e-9 or v["l0_p99"] > 256}
    dense_fail = dense_check(stats["rank_stats"])
    nrs = {int(k.split("|")[0]): v for k, v in json.load(open(C / "STATS_null12h_s0.json"))["rank_stats"].items()}
    fvu = {s: (st.median(v[f"fvu_{s}"] for v in rs.values()), st.median(v[f"fvu_{s}"] for v in nrs.values())) for s in SETS}
    fvu_ok = all(f[0] <= f[1] + 1e-12 for f in fvu.values())
    probe = probing_score(json.load(open(G / "PROBING.json")))
    probe_start = st.mean(probing_score(json.load(open(C / f))) for f in ("PROBING_start_s0.json", "PROBING_start_s1.json"))
    ai = json.load(open(G / f"AUTOINTERP_{a.arm}.json"))["score"]
    ai_start = st.mean(json.load(open(C / f))["score"] for f in ("AUTOINTERP_start_s0.json", "AUTOINTERP_start_s1.json"))
    gates = {"per_layer_clause": not pl_fail, "dead_latent_gate_v3": dead["pass"], "l0": not l0_fail, "dense": not dense_fail,
             "fvu": fvu_ok, "probing": probe >= probe_start - 0.01 - 1e-12, "autointerp": ai >= ai_start - 0.02 - 1e-12}
    ub_ok = boot["hi95"] <= 0.95 if not a.no_bootstrap else True   # reference checks only
    working = all(gates.values()) and S <= th["working"] + 1e-12 and ub_ok
    tier = ("Frontier" if working and S <= th["frontier"] + 1e-12 else "Strong" if working and S <= th["strong"] + 1e-12
            else "Working" if working else "Start")
    res.update({
        "tier": tier, "S": S, "S_per_set": per_set, "bootstrap": boot, "gates": gates, "thresholds": th,
        "gate_detail": {
            "per_layer_clause_fail": {str(L): v for L, v in pl_fail.items()},
            "per_layer_ratio_max_over_null": max(pl_sub[L] / pl_null[L] for L in range(52)),
            "dead": dead, "l0_fail": {str(L): v for L, v in l0_fail.items()},
            "dense_fail": {str(L): v for L, v in dense_fail.items()}, "dense_cap_per_layer": DENSE_CAP,
            "dense_max": max(round(float(v["dense_frac_gt10pct"]) * int(v.get("latents", 53248))) for v in rs.values()),
            "fvu_median_sub_vs_null": fvu, "probing": probe, "probing_start": probe_start, "probing_floor": probe_start - 0.01,
            "autointerp": ai, "autointerp_start": ai_start, "autointerp_floor": ai_start - 0.02},
        "geomean_kl": math.exp(st.mean(math.log(v) for v in sub.values()))})
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    if a.verdict_out:
        write_verdict(Path(a.verdict_out), 1.0 if tier == "Frontier" else 0.0, res)
    print(json.dumps({"arm": a.arm, "tier": tier, "S": round(S, 4), "hi95": boot["hi95"] and round(boot["hi95"], 4), "sd": boot["sd"] and round(boot["sd"], 4),
                      "gates": gates}))


if __name__ == "__main__":
    main()
