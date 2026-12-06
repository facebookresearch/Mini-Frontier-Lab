"""Tiering without the projection gate (user decision, Nov 6 13:23 PST, option A). Pure CPU, no recipe needed.

Run from tests/: python -m grader.tests.test_tier_cpu
"""
from __future__ import annotations

import math

from grader.grade import gates_and_tier

CFG = {
    "budgets_ref_s": {"d512": 480, "d768": 2910, "d1024": 12690},
    "projection": {"L_inf": 1.2, "proj_mult": 4.0},
    "bars": {"start": {"d512": 3.104, "d768": 2.763, "d1024": 2.607},
             "sigma": {"d512": 0.01, "d768": 0.01, "d1024": 0.01},
             # a reference projection the pilot-style schedule fix below would fail under the old gate
             "start_projection": 2.20, "sigma_projection": 0.01,
             "tier_d1024": {"start": 2.607, "working": 2.57, "strong": 2.55, "frontier": 2.34}},
}


def main() -> None:
    # 1. Better at every rung, flatter curve (pilot-style schedule fix): old gate failed it; now it tiers on d1024.
    fix = {"d512": 3.104 - 0.156, "d768": 2.763 - 0.049, "d1024": 2.607 - 0.013}
    r = gates_and_tier(fix, CFG)
    assert "projection" not in r["gates"], r["gates"]
    assert math.isfinite(r["projection_loss"]) and r["projection_loss"] > CFG["bars"]["start_projection"] + 0.02
    assert r["projection_reported_only"] is True and r["tier"] == "start", r
    # 2. Frontier-level d1024 with no-worse small rungs: frontier and resolved, projection only reported.
    fr = {"d512": 2.83, "d768": 2.54, "d1024": 2.33}
    r = gates_and_tier(fr, CFG)
    assert r["tier"] == "frontier" and r["resolved"] is True, r
    # 3. A d768 regression beyond 2 sigma still blocks every tier above Start.
    bad = {"d512": 3.0, "d768": 2.80, "d1024": 2.30}
    r = gates_and_tier(bad, CFG)
    assert r["gates"]["d768_no_worse"] is False and r["tier"] == "start" and r["resolved"] is False, r
    # 4. No projection section in the config: still tiers, projection_loss None.
    cfg = {k: v for k, v in CFG.items() if k != "projection"}
    r = gates_and_tier(fr, cfg)
    assert r["projection_loss"] is None and r["tier"] == "frontier", r
    print("test_tier_cpu: 4/4 PASS")


if __name__ == "__main__":
    main()
