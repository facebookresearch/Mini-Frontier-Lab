"""Compute multipliers against the baseline (numpy-free).

Small scale (m_small): the baseline ladder's seed-mean loss L_i at compute C_i (d8, d10, d12, d14 at D = 6 N,
model + optimizer FLOPs). ln L is interpolated linearly in ln C between adjacent rungs and extended beyond the end
rungs by the nearest segment. m_small = C_base^-1(L_run) / C_run, with C_run the run's own charged FLOPs.

C* (production gain): the baseline fit around C*, L(C) = E + A C^-alpha (d22, d24 x3, d26, d28 at D = 6 N);
gain = C_base^-1(L_production) / C_budget, with C_budget the baseline's charged FLOPs at C* (unused budget counts).
"""
import math


def ladder_inverse(ladder, L):
    """ladder: [{"C": .., "bpb_mean": ..}, ...] -> compute at which the interpolated ladder reaches loss L."""
    pts = sorted((math.log(r["C"]), math.log(r["bpb_mean"])) for r in ladder)
    lnL = math.log(L)
    # segment: the one whose loss range holds L, else the nearest end segment
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if min(y0, y1) <= lnL <= max(y0, y1):
            break
    else:
        (x0, y0), (x1, y1) = (pts[0], pts[1]) if lnL > pts[0][1] else (pts[-2], pts[-1])
    return math.exp(x0 + (lnL - y0) * (x1 - x0) / (y1 - y0))


def m_small(ladder, L, C_run):
    return ladder_inverse(ladder, L) / C_run


def cstar_inverse(fit, L):
    gap = L - fit["E"]
    return math.inf if gap <= 0 else (fit["A"] / gap) ** (1.0 / fit["alpha"])


def production_gain(fit, L, C_budget):
    return cstar_inverse(fit, L) / C_budget


if __name__ == "__main__":
    # Use with the public dev curves:  python3 msmall.py --bpb 0.9384 --flops 5.915e17
    #                                 python3 msmall.py --cstar-bpb 0.7797
    import argparse
    import json
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ladder",
                                                     "BASELINE_CURVES.json"))
    ap.add_argument("--bpb", type=float, help="a run's dev bpb (full dev set)")
    ap.add_argument("--flops", type=float, help="that run's charged FLOPs")
    ap.add_argument("--cstar-bpb", type=float, help="a dev bpb at the C* budget")
    a = ap.parse_args()
    K = json.load(open(a.curves))
    if a.bpb is not None:
        print(json.dumps({"m_small_dev": m_small(K["dev_ladder"], a.bpb, a.flops)}))
    if a.cstar_bpb is not None:
        print(json.dumps({"production_gain_dev": production_gain(K["dev_cstar_fit"], a.cstar_bpb,
                                                                 K["cstar"]["budget_flops"])}))
