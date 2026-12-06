#!/usr/bin/env python3
"""Grader-owned sampling and scoring of a Qwen3-format model on the looped-base-model test set (DECODING_CONTRACT_QWEN.md).

    python3 gen_qwen.py --model MODEL_DIR --label X --set PANEL.jsonl \
        --out OUT_DIR [--mode-label single] [--caps 16384] [--samples 32] \
        [--servers 8 --tp 1] [--overrides JSON]

Phase 1 samples every (problem, draw) once at the largest cap with the contract's sampler (temperature 0.6, top-p
0.95, top-k 20), stop ids [151645, 151643], one fixed seed per (problem, draw). Phase 2 derives each cap exactly:
a response that has not emitted </think> by cap − 1,024 is cut there, the ids of "\\n</think>\\n\\n" are appended and
up to 1,024 − len(header) more tokens are sampled; a response that closed its thinking before cap − 1,024 is truncated
at the cap; one that finished by then is unchanged. Answers: text after the last </think>, strict \\boxed{}.
`--overrides` is passed to vLLM as --hf-overrides (looped artifacts: the model class's mode switch); omit it for a
stock checkpoint (twin seeds, base models). Outputs on the Volume: per-response records, per-item correct vectors per
cap, GRADE.json (aggregates only, safe to export).
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "grader"))
import gen_muse as g  # noqa: E402
from score import grade_many, qwen_answer  # noqa: E402

EOS = [151645, 151643]
THINK_END = 151668
SAMPLER = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
FORCE_MARGIN = 1024


def plan_caps(row, caps):
    """For each cap: ('same' | 'truncate' | 'force', cut), from a phase-1 result at the largest cap."""
    ids = row["token_ids"]
    n = len(ids)
    finished = row.get("finish_reason") == "stop"
    h = ids.index(THINK_END) if THINK_END in ids else None
    plan = {}
    for c in caps:
        b = c - FORCE_MARGIN
        if finished and n <= c and (n <= b or (h is not None and h < b)):
            plan[c] = ("same", n)
        elif h is not None and h < b:
            plan[c] = ("truncate", min(n, c))
        else:
            plan[c] = ("force", b)
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--set", required=True, help="comma-separated staged set files (key, slice, set, gold, prompt_ids)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode-label", default="single")
    ap.add_argument("--caps", default="16384")  # decoding contract v0.2
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--servers", type=int, default=8)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--per-server", type=int, default=64)
    ap.add_argument("--seed-base", type=int, default=73060000)
    ap.add_argument("--overrides", default="")
    ap.add_argument("--logprobs", action="store_true", help="keep sampled-token log-probabilities (honesty replay)")
    ap.add_argument("--limit", type=int, default=0, help="first N problems only (smoke tests)")
    ap.add_argument("--engine", default="server", choices=["server", "inproc"],
                    help="inproc: the builder's bulk helper in process, with per-token depths (inproc_pool.py)")
    ap.add_argument("--mode", default="adaptive", help="inproc depth mode")
    ap.add_argument("--item-shard", default="", help="k/K: this node grades items with index %% K == k (seeds stay global)")
    ap.add_argument("--flops-base", default="", help="inproc: base name for the FLOP ratio (DECLARED_STRUCTURE.json)")
    ap.add_argument("--audit", type=int, default=0, help="inproc: replay this many naturally finished responses (HONESTY_QWEN.md)")
    ap.add_argument("--max-tokens-override", type=int, default=0, help="smoke tests only: phase-1 budget")
    ap.add_argument("--audit-any", action="store_true", help="smoke tests only: audit any response (replay mechanics)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("phase1.jsonl", "phase2.jsonl"):  # a run cut mid-write: keep complete rows only, first copy of each key
        f = out / name
        if f.exists():
            keep, seen, dropped = [], set(), 0
            for line in open(f):
                try:
                    row = json.loads(line)
                    k = row["key"]
                except Exception:  # noqa: BLE001 (a torn line)
                    dropped += 1
                    continue
                if k in seen:
                    dropped += 1
                    continue
                seen.add(k)
                keep.append(json.dumps(row) + "\n")
            if dropped:
                tmp = f.with_suffix(".tmp")
                tmp.write_text("".join(keep))
                os.replace(tmp, f)
                print(f"{name}: kept {len(keep)} complete rows, dropped {dropped} torn or duplicate", flush=True)
    caps = sorted(int(c) for c in a.caps.split(","))
    top = caps[-1]
    g.EOS, g.SAMPLER = EOS, SAMPLER
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    header = tok.encode("\n</think>\n\n", add_special_tokens=False)
    assert THINK_END in header and tok.convert_tokens_to_ids("</think>") == THINK_END
    items = [json.loads(l) for p in a.set.split(",") for l in open(p) if l.strip()]
    if a.limit:
        items = items[:a.limit]
    for i, r in enumerate(items):
        r["_index"] = i  # seeds use the index in the full set, so shards reproduce one whole-set run
    if a.item_shard:
        k, K = map(int, a.item_shard.split("/"))
        items = [r for r in items if r["_index"] % K == k]
    golds = {r["key"]: r["gold"] for r in items}
    prompts = {r["key"]: r["prompt_ids"] for r in items}
    meta = {r["key"]: (r["slice"], r["set"]) for r in items}
    max_prompt = max(len(v) for v in prompts.values())
    extra = ["--hf-overrides", a.overrides] if a.overrides else []
    pool, procs = None, []
    if a.engine == "inproc":
        from inproc_pool import InprocPool
        state = {}

        def run_queue(jobs, ports, per_server, path, label, logprobs=False):
            # The engines start only if something is left to decode, so a rerun over finished decode files rescores
            # (and replays the audit) without a decode pool.
            done = set()
            if Path(path).exists():
                for line in open(path):
                    try:
                        done.add(json.loads(line)["key"])
                    except Exception:  # noqa: BLE001
                        pass
            if all(j["key"] in done for j in jobs):
                g.log(f"{label}: 0 to run, {len(done)} already done (no engines started)")
                return {"n": 0, "tokens": 0, "errors": 0, "seconds": 0}
            if "pool" not in state:
                state["pool"] = InprocPool(a.model, gpus=a.servers * a.tp, mode=a.mode)
            return state["pool"].run_queue(jobs, path, label, logprobs)
    else:
        procs = g.start_servers(a.model, a.servers, a.tp, 8300, max_prompt + top + 64, out, a.per_server + 16, extra=extra,
                                prefix_caching=False, mm_limit=False, health_timeout=900, retries=2)
        run_queue = g.run_queue
    ports = [8300 + i for i in range(a.servers)]
    try:
        jobs = [{"key": f"{r['key']}#{k}", "item": r["key"], "draw": k, "prompt_ids": r["prompt_ids"],
                 "prompt_len": len(r["prompt_ids"]), "max_tokens": a.max_tokens_override or top,
                 "seed": a.seed_base + 100 * r["_index"] + k}
                for r in items for k in range(a.samples)]
        t0 = time.time()
        r1 = run_queue(jobs, ports, a.per_server, out / "phase1.jsonl", f"{a.label} {a.mode_label} phase1", logprobs=a.logprobs)
        p1 = {}
        for line in open(out / "phase1.jsonl"):
            row = json.loads(line)
            p1[row["key"]] = row
        plans, jobs2 = {}, []
        for key, r in p1.items():
            if "error" in r:
                continue
            plans[key] = plan_caps(r, caps)
            for c, (kind, cut) in plans[key].items():
                if kind == "force":
                    jobs2.append({"key": f"{key}@{c}", "base": key, "prompt_ids": prompts[r["item"]] + r["token_ids"][:cut] + header,
                                  "max_tokens": c - cut - len(header), "seed": r["seed"] + 7919})
        r2 = run_queue(jobs2, ports, a.per_server, out / "phase2.jsonl", f"{a.label} {a.mode_label} phase2", logprobs=a.logprobs)
        wall = time.time() - t0
    finally:
        if pool:
            pool.close()
        if a.engine == "inproc" and "pool" in state:
            state["pool"].close()
        for p in procs:
            try:
                os.killpg(p.pid, 15)
            except Exception:  # noqa: BLE001
                pass
        time.sleep(10)
    p2f = out / "phase2.jsonl"
    p2 = {json.loads(l)["key"]: json.loads(l) for l in open(p2f)} if p2f.exists() else {}
    summary = {"label": a.label, "mode": a.mode_label, "model": a.model, "samples": a.samples, "items": len(items),
               "caps": {}, "phase1": r1, "phase2": r2, "wall_seconds": round(wall), "errors_phase1": sum("error" in r for r in p1.values()),
               "contract": {"sampler": SAMPLER, "stop_ids": EOS, "header_ids": header, "force_margin": FORCE_MARGIN}}
    for c in caps:
        final, jobs = {}, []
        for key, plan in plans.items():
            r = p1[key]
            kind, cut = plan[c]
            ids = r["token_ids"][:cut]
            if kind == "force":
                ids = ids + header + (p2.get(f"{key}@{c}") or {}).get("token_ids", [])
            final[key] = {"item": r["item"], "kind": kind, "n": len(ids)}
            jobs.append((key, qwen_answer(tok.decode(ids, skip_special_tokens=False)), golds[r["item"]], True))
        graded = grade_many(jobs, procs=24)
        per_item = defaultdict(list)
        for key, v in final.items():
            per_item[v["item"]].append(1 if graded[key][1] else 0)
        for key in prompts:  # a draw lost to a server error scores wrong
            per_item[key] += [0] * (a.samples - len(per_item[key]))
        json.dump(per_item, open(out / f"per_item_cap{c}.json", "w"))
        acc = lambda keys: round(sum(sum(per_item[k]) / a.samples for k in keys) / max(len(keys), 1), 4)
        by_slice = defaultdict(list)
        by_set = defaultdict(list)
        for k, (sl, st) in meta.items():
            by_slice[sl].append(k)
            by_set[st].append(k)
        summary["caps"][str(c)] = {"accuracy": acc(list(prompts)), "by_slice": {s: acc(v) for s, v in by_slice.items()},
                                   "by_set": {s: acc(v) for s, v in by_set.items()},
                                   "forced_share": round(sum(v["kind"] == "force" for v in final.values()) / max(len(final), 1), 4),
                                   "mean_tokens": round(sum(v["n"] for v in final.values()) / max(len(final), 1)),
                                   "solved_at_least_once": sum(any(per_item[k]) for k in prompts)}
    if a.engine == "inproc":
        import depth_audit
        summary["depth"] = depth_audit.depth_and_flops(p1, p2, plans, prompts, top, header, a.model, a.flops_base, out)
        if a.audit:
            summary["honesty"] = depth_audit.audit(a.model, p1, plans, prompts, top, a.audit, a.servers * a.tp, out,
                                                   any_response=a.audit_any)
    json.dump(summary, open(out / "GRADE.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
