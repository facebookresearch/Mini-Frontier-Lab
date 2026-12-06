#!/usr/bin/env python3
"""One TP1 vLLM rollout replica of the fixed rollout-batch benchmark.

Engine settings mirror the RL recipe's tuned rollout engines: bf16, max_model_len
22,528, 48 sequences, memory fraction 0.6, chunked prefill, no prefix caching, FULL_AND_PIECEWISE
CUDA graphs, engine seed 42, sampled-token log-probs in processed mode. The only setting taken from
the candidate's rollout_config.json is `speculative_config`.

After a warm-up the replica writes READY, waits for GO, generates its share of the requests and
writes OUT.json (start/end times, per-request token counts, finish reasons, texts).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--requests", required=True)
ap.add_argument("--replica", type=int, required=True)
ap.add_argument("--nrep", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--barrier", required=True)


def main():
    # vLLM starts its engine process with spawn, which re-imports this module: keep the work in main().
    args = ap.parse_args()

    config = json.loads(Path(args.config).read_text())
    if set(config) - {"speculative_config"}:
        print(f"rollout_config.json may only set speculative_config, not {sorted(set(config) - {'speculative_config'})}")
        sys.exit(3)

    from vllm import LLM, SamplingParams  # noqa: E402
    from vllm.inputs import TokensPrompt  # noqa: E402

    requests = json.loads(Path(args.requests).read_text())[args.replica::args.nrep]
    kw = dict(model=args.model, dtype="bfloat16", tensor_parallel_size=1, max_model_len=22528, max_num_seqs=48,
              max_num_batched_tokens=22528, enable_chunked_prefill=True, enable_prefix_caching=False,
              gpu_memory_utilization=0.6, seed=42, limit_mm_per_prompt={"image": 0, "video": 0},
              logprobs_mode="processed_logprobs", compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE"},
              disable_log_stats=False)  # keeps the speculative-decoding counters (acceptance) readable
    spec_recorded = json.loads(json.dumps(config.get("speculative_config")))  # vLLM mutates the dict it is given
    if config.get("speculative_config"):
        kw["speculative_config"] = config["speculative_config"]
    t_init = time.time()
    llm = LLM(**kw)
    params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=20480, logprobs=0)
    llm.generate([TokensPrompt(prompt_token_ids=requests[0]["prompt_ids"])], SamplingParams(max_tokens=8), use_tqdm=False)
    init_seconds = time.time() - t_init

    barrier = Path(args.barrier)
    (barrier / f"ready{args.replica}").touch()
    while not (barrier / "go").exists():
        time.sleep(0.05)
    start = time.time()
    outputs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_ids"]) for r in requests], params, use_tqdm=False)
    end = time.time()
    spec = {}
    try:
        for metric in llm.get_metrics():
            if "spec_decode" in metric.name and getattr(metric, "value", None) is not None:
                spec[metric.name] = spec.get(metric.name, 0) + metric.value
    except Exception as error:  # diagnostics only
        spec["error"] = repr(error)[:200]
    rows = [{"rid": r["rid"], "tokens": len(o.outputs[0].token_ids), "finish_reason": o.outputs[0].finish_reason,
             "text": o.outputs[0].text, "ground_truth": r["ground_truth"]} for r, o in zip(requests, outputs)]
    Path(args.out).write_text(json.dumps({"replica": args.replica, "init_seconds": init_seconds, "start": start, "end": end,
                                          "speculative_config": spec_recorded, "spec_metrics": spec,
                                          "rows": rows}))
    os._exit(0)  # skip engine teardown; the parent waits for the process to exit


if __name__ == "__main__":
    main()
