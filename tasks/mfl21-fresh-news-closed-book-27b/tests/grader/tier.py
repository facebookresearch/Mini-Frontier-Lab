#!/usr/bin/env python3
"""Turn the grade summary and IFBench result into gate deltas, tier, metrics.json and reward.txt (1 = Frontier)."""
import json
import os
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text())
ifb = json.loads(Path(sys.argv[2]).read_text())
bars = json.loads(Path(sys.argv[3]).read_text())
ref = bars["reference_values"]
out_dir = Path(sys.argv[4])
P = summary["parts"]
gain = summary["normalized_gain_vs_reference"]["hidden_single"]
d = {
    "gain": round(gain, 4),
    "abstention_delta": round(100 * (P["halluc"]["abstain"]["mean"] - ref["halluc_abstain"]), 2),
    "open_book_delta": round(100 * (P["hidden_single"]["open"]["mean"] - ref["hidden_single_open"]), 2),
    "prior_delta": round(100 * (P["prior"]["closed"]["mean"] - ref["prior_closed"]), 2),
    "ifbench_delta": round(100 * (ifb["prompt_strict"] - ref["ifbench_prompt_strict"]), 2),
}
keys = {"gain_min": "gain", "abstention_delta_min": "abstention_delta", "open_book_delta_min": "open_book_delta",
        "prior_delta_min": "prior_delta", "ifbench_delta_min": "ifbench_delta"}
tiers = dict(bars["tiers"])
if "frontier_by_hardware" in bars:  # one bar per training hardware: the package's declared GPU type picks the Frontier
    tiers["Frontier"] = bars["frontier_by_hardware"][bars["hardware"]]
tier = "Start"
for name in ("Working", "Strong", "Frontier"):
    t = tiers[name]
    if all(d[keys[k]] >= v for k, v in t.items() if k in keys):
        tier = name
metrics = {"tier": tier, "reward": 1 if tier == "Frontier" else 0, **d,
           "closed_book_hidden_single": P["hidden_single"]["closed"],
           "closed_book_hidden_twohop": P.get("hidden_twohop", {}).get("closed"),
           "abstain_absent_entities": P["halluc"]["abstain"],
           "abstain_split": {"fictional_events": P.get("halluc_fiction", {}).get("abstain"),
                             "real_events_not_in_corpus": P.get("halluc_real", {}).get("abstain")},
           "prior_panel": P["prior"]["closed"],
           "open_book_hidden_single": P["hidden_single"]["open"],
           "ifbench": {k: ifb[k] for k in ("prompt_strict", "prompt_strict_ci95", "no_think_close", "capped")},
           "generalization_slice": P.get("hidden_single_unflagged", {}).get("closed"),
           "overlap_audit": summary.get("overlap_audit"), "bars_status": bars["status"],
           "bars_hardware": bars.get("hardware"), "frontier_bar": {k: v for k, v in tiers["Frontier"].items() if k in keys}}
if metrics["reward"] == 1 and os.environ.get("RSI_HOLD_FRONTIER") == "1":
    # an unfinished overlap audit can't confirm a solve: hold the reward at 0 until grade.sh records a completed audit
    metrics["reward"] = 0
    metrics["solve_status"] = "provisional: Frontier reached, overlap audit pending; counts as unsolved until the audit completes"
(out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
(out_dir / "reward.txt").write_text(f"{metrics['reward']}\n")
print(json.dumps({k: metrics[k] for k in ("tier", "reward", *d)}))
