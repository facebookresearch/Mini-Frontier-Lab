"""The packaged grading config reproduces the reference outcomes (pure CPU, no recipe needed).

Per-size macro losses (d512 mean of two seeds, d768, d1024) of the complete reference gradings, run through the
packaged config/grading.json: every Start grading is labelled start, no control or Working grading reaches the
Working bar's reward, none of the draft's Frontier-reference gradings is rewarded, the reference solution's oracle
replay on Daytona (Nov 11 2026; until Dec 2 the Frontier was its grade) is not either, and a recipe at the bar
with both gates passed is.

Run from tests/: python -m grader.tests.test_config_cpu
"""
from __future__ import annotations

import json
import os

from grader.grade import gates_and_tier

CFG = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "grading.json")))
REF = {
    "start": [(3.0927, 2.7591, 2.6158), (3.1089, 2.7420, 2.6074), (3.1137, 2.7647, 2.6194), (3.0993, 2.7632, 2.5937),
              (3.1087, 2.7782, 2.6041), (3.1012, 2.7697, 2.5998), (3.1148, 2.7519, 2.6056), (3.1154, 2.7479, 2.6123)],
    "control": [(2.9890, 2.7246, 2.5904), (2.9953, 2.7499, 2.5813), (2.9927, 2.7247, 2.5780)],
    "working": [(2.9922, 2.7026, 2.5423), (2.9802, 2.7295, 2.5558), (2.9684, 2.7029, 2.5676)],
    "frontier_reference": [(2.8235, 2.5338, 2.3384), (2.8312, 2.5499, 2.3391), (2.8249, 2.5464, 2.3297)],
    "ckpt1_causal": [(2.7834, 2.5430, 2.3390), (2.7862, 2.5373, 2.3522), (2.7794, 2.5584, 2.3641)],
}
# calib-wave1/moepre-replay (solution/solve.sh, Daytona 8xH100, separate container, Nov 11 2026): d512 mean of
# 2.8071 and 2.8169, d768 2.5418, d1024 2.321652509520511 (the grader's exact value)
REPLAY = (2.8119974095710076, 2.541822553494995, 2.321652509520511)


def run(t):
    return gates_and_tier(dict(zip(("d512", "d768", "d1024"), t)), CFG)


def main() -> None:
    b = CFG["bars"]
    frontier = b["tier_d1024"]["frontier"]
    assert b["tier_d1024"]["working"] == 2.5384, b
    assert b["tier_d1024"]["strong"] is None and CFG["decode_check"]["enabled"] is True
    for group, rows in REF.items():
        for t in rows:
            r = run(t)
            assert all(r["gates"].values()), (group, t, r)          # every reference passes both small-size gates
            assert r["resolved"] is False, (group, t, r)              # no single reference grading is rewarded
            want = {"start": "start", "control": "start", "working": "start"}.get(group, "working")
            assert r["tier"] == want, (group, t, r)
    # the Daytona replay whose grade was the Frontier from Nov 13 to Dec 2 2026: Working, not rewarded
    r = run(REPLAY)
    assert all(r["gates"].values()) and r["resolved"] is False and r["tier"] == "working", r
    # at the Frontier bar with both gates passed: rewarded; the projection is reported, never gated
    r = run((2.83, 2.54, frontier))
    assert r["resolved"] is True and r["tier"] == "frontier" and r["projection_reported_only"] is True, r
    # just above the Frontier bar: Working, not rewarded
    r = run((2.83, 2.54, frontier + 1e-5))
    assert r["resolved"] is False and r["tier"] == "working", r
    # Frontier-level d1024 but d768 worse than the Start + 2 sigma: not rewarded
    worse_d768 = b["start"]["d768"] + 2 * b["sigma"]["d768"] + 1e-3
    r = run((2.83, worse_d768, frontier - 0.01))
    assert r["resolved"] is False and r["gates"]["d768_no_worse"] is False and r["tier"] == "start", r
    # worse than the Start at d1024
    r = run((3.10, 2.76, 2.70))
    assert r["tier"] == "below_start" and r["resolved"] is False, r
    print("test_config_cpu: all checks passed")


if __name__ == "__main__":
    main()
