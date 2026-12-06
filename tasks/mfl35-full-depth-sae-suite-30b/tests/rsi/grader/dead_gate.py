"""Dead-latent validity gate (Nov 3): a check against collapse, not a score bar.

Rule: per layer, dead fraction <= max(2%, worst graded reference run at that layer) + margin, and the suite median
<= 5%. Margin: 2 points in v1 (ruling 09:14), 3 points in v2 (ruling 18:42, after the honest layout-only route missed v1). The per-layer limits are computed once from the reference runs graded by packaging time and frozen into the
package as constants (`freeze`); later references never loosen them.

    python3 -m grader.dead_gate freeze --ref STATS_a.json --ref STATS_b.json ... --out DEAD_GATE_LIMITS.json
    python3 -m grader.dead_gate check --limits DEAD_GATE_LIMITS.json --stats STATS_submission.json

"Dead" is the grader's own count from the splice stage: a latent whose code is never > 0 on any hidden token
(`grader/stats.py`, from per-latent firing counts over all three hidden sets).
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

FLOOR, MARGIN, MEDIAN_CAP = 0.02, 0.02, 0.05


def dead_by_layer(stats: dict) -> dict[int, float]:
    return {int(k.split("|")[0]): float(v["dead_frac"]) for k, v in stats["rank_stats"].items()}


def freeze(ref_stats: list[dict], names: list[str], margin: float = MARGIN) -> dict:
    per_ref = [dead_by_layer(s) for s in ref_stats]
    layers = sorted(set.intersection(*(set(d) for d in per_ref)))
    worst = {L: max(d[L] for d in per_ref) for L in layers}
    return {"schema": "musesae.dead_gate_limits/v1",
            "rule": f"dead <= max(2%, worst reference) + {round(margin * 100)} points per layer; suite median <= 5%",
            "floor": FLOOR, "margin": margin, "median_cap": MEDIAN_CAP, "references": names,
            "worst_reference": {str(L): worst[L] for L in layers},
            "limits": {str(L): max(FLOOR, worst[L]) + margin for L in layers}}


def check(limits: dict, dead: dict[int, float]) -> dict:
    lim = {int(k): v for k, v in limits["limits"].items()}
    missing = [L for L in lim if L not in dead]
    over = {L: (dead[L], lim[L]) for L in lim if L in dead and dead[L] > lim[L]}
    med = st.median(dead[L] for L in lim if L in dead) if dead else 1.0
    ok = not missing and not over and med <= limits["median_cap"]
    return {"pass": ok, "layers_over_limit": {str(L): {"dead": d, "limit": l} for L, (d, l) in over.items()},
            "missing_layers": missing, "suite_median": med, "median_cap": limits["median_cap"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("freeze", "check"))
    ap.add_argument("--ref", action="append", default=[])
    ap.add_argument("--limits")
    ap.add_argument("--stats")
    ap.add_argument("--out")
    ap.add_argument("--margin", type=float, default=MARGIN, help="points added to the worst reference per layer (v1 0.02, v2 0.03)")
    a = ap.parse_args()
    if a.mode == "freeze":
        out = freeze([json.loads(Path(p).read_text()) for p in a.ref], a.ref, a.margin)
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(json.dumps({k: out[k] for k in ("rule", "references")}, indent=1))
    else:
        res = check(json.loads(Path(a.limits).read_text()), dead_by_layer(json.loads(Path(a.stats).read_text())))
        print(json.dumps(res, indent=1))
        sys.exit(0 if res["pass"] else 8)


if __name__ == "__main__":
    main()
