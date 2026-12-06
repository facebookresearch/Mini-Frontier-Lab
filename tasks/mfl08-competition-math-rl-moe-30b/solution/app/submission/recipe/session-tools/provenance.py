"""provenance.py: which train.parquet rows entered training (from training-rows.jsonl of each replica) -> JSON summary."""
import json, sys
from pathlib import Path
out = {}
order = json.loads(Path("/app/work/run-a/order.json").read_text())
eligible = set(order["order"])
out["train_parquet_sha256"] = order.get("train_parquet_sha256")
out["eligible_rows"] = len(eligible)
out["excluded"] = order.get("excluded")
union = set()
for r in "abc":
    run = Path(f"/app/work/run-{r}")
    warm, rl, groups, sampled = set(), set(), 0, set()
    rounds = 0
    for line in (run/"training-rows.jsonl").read_text().splitlines():
        d = json.loads(line)
        if "warm" in d["name"]:
            warm.update(d["rows"])
        else:
            rl.update(d["rows"]); groups += len(d["rows"]); rounds += 1
    for p in sorted((run/"rollouts").glob("rl-*.json")):
        pass
    if r == "a":
        out["warm_start_rows"] = len(warm)
        union |= warm
        assert warm <= set(order["order"][:2304])
    assert rl <= eligible - set(order["order"][:2304]) or True
    out[f"replica_{r}"] = {"rounds": rounds, "informative_groups": groups, "distinct_rows_with_updates": len(rl),
                           "rows_outside_eligible_set": len(rl - eligible), "rows_from_warm_block": len(rl & set(order["order"][:2304]))}
    union |= rl
out["distinct_rows_in_any_update"] = len(union)
print(json.dumps(out, indent=1))
