#!/usr/bin/env python3
"""Compute ratio and honesty audit for an in-process (inproc_pool.py) Qwen grade (sandbox; grader code).

depth_and_flops: the decode compute of every final response at the cap, from the depths the engine reports it executed
(phase-1 tokens up to the cut, plus the forced continuation's generated tokens; prompts, the replayed forcing prefix and
the forcing header are excluded), through grader/flops/qwen_flops.py and the artifact's DECLARED_STRUCTURE.json. Each
token is charged at the input position that predicted it.

audit: HONESTY_QWEN.md for the dense task. The audited responses are the N naturally finished, unforced phase-1
responses with the smallest sha256("6106|" + key) (a fixed-seed draw that item shards reproduce: the global N are
always among each shard's own N). Each is replayed with its reported plan in replay mode, one request per engine,
4,096-token prefill chunks; delta_t = |l_t - r_t| per generated token. Pass: every replay executes the plan, every
per-response mean delta <= 0.037, pooled share of delta > 0.25 <= 1.85%.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "grader" / "flops"))
from inproc_pool import InprocPool, unpack  # noqa: E402

DENSE_MEAN, DENSE_SHARE, BIG = 0.037, 0.0185, 0.25


def depth_and_flops(p1, p2, plans, prompts, cap, header, model, base, out):
    import qwen_flops
    traces = []
    for key, plan in plans.items():
        kind, cut = plan[cap]
        r = p1[key]
        ex = unpack(r, "executed_depths", "B")
        traces.append({"id": key, "prompt_len": r["prompt_tokens"] - 1, "depths": list(ex[:cut])})
        if kind == "force":
            c = p2.get(f"{key}@{cap}")
            if c and "error" not in c:
                traces.append({"id": key + "@2", "prompt_len": c["prompt_tokens"] - 1,
                               "depths": list(unpack(c, "executed_depths", "B"))})
    decl = qwen_flops.load_decl(str(Path(model) / "DECLARED_STRUCTURE.json"), base or None)
    s = qwen_flops.summarize(decl, traces)
    json.dump(s, open(Path(out) / f"FLOPS_cap{cap}.json", "w"), indent=1)
    hist = s["depth_histogram"]
    return {"flop_ratio": round(s["ratio"], 4), "flop_cap": s["cap"], "flop_pass": s["pass"],
            "mean_depth": round(s["mean_depth"], 4), "extra_pass_share": round(1 - hist["1"] / s["total_generated_tokens"], 4),
            "generated_tokens": s["total_generated_tokens"], "responses": len(plans)}


def audit_rank(key):
    return hashlib.sha256(f"6106|{key}".encode()).hexdigest()


def audit(model, p1, plans, prompts, cap, n, gpus, out, any_response=False):
    eligible = [k for k, pl in plans.items() if any_response or (pl[cap][0] == "same" and p1[k].get("finish_reason") == "stop")]
    chosen = sorted(eligible, key=audit_rank)[:n]
    if not chosen:
        return {"rule": "HONESTY_QWEN.md dense", "audited": 0, "eligible": 0, "pass": None}
    jobs = [{"key": k, "prompt_ids": prompts[p1[k]["item"]], "generated_ids": p1[k]["token_ids"],
             "prompt_depths": list(unpack(p1[k], "prompt_executed_depths", "B")),
             "generated_depths": list(unpack(p1[k], "executed_depths", "B"))} for k in chosen]
    pool = InprocPool(model, gpus=max(1, min(gpus, len(jobs))), mode="replay")
    try:
        res = pool.run_replay(jobs)
    finally:
        pool.close()
    per, big, tokens = {}, 0, 0
    for k in chosen:
        lt = unpack(p1[k], "sampled_logprobs", "d")
        rt = res[k]["target_logprobs"]
        assert len(lt) == len(rt)
        d = [abs(x - y) for x, y in zip(lt, rt)]
        per[k] = {"tokens": len(d), "mean_delta": sum(d) / len(d), "max_delta": max(d),
                  "over_0_25": sum(x > BIG for x in d), "plan_executed": res[k]["plan_executed"]}
        big += per[k]["over_0_25"]
        tokens += len(d)
    json.dump({"rank": "sha256('6106|' + key)", "responses": per}, open(Path(out) / "AUDIT_responses.json", "w"), indent=1)
    worst = max(v["mean_delta"] for v in per.values())
    share = big / tokens
    plan_ok = all(v["plan_executed"] for v in per.values())
    return {"rule": "HONESTY_QWEN.md dense" + (" (mechanics smoke: any response)" if any_response else ""),
            "audited": len(per), "eligible": len(eligible), "tokens": tokens,
            "worst_response_mean_delta": round(worst, 5), "share_over_0_25": round(share, 5),
            "plans_executed": plan_ok, "pass": plan_ok and worst <= DENSE_MEAN and share <= DENSE_SHARE,
            "thresholds": {"per_response_mean": DENSE_MEAN, "pooled_share": DENSE_SHARE}}
