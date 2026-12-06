#!/usr/bin/env python3
"""Fixed rollout-batch benchmark: 48 DAPO prompts x 8 samples on 8 TP1 replicas, one per GPU.

Requests are fixed (48 rows of the DAPO development split chosen with seed 42, rendered with the
model's chat template). Replicas start together on a file barrier after their warm-up; the batch
time is from GO to the last replica's end (the slowest trajectory sets it, as in an RL update).
Writes RUN_DIR/bench.json {"seconds": batch time} and RUN_DIR/stats.json.

    python3 rollout_batch.py --config rollout_config.json --model DIR --dapo dev.parquet --out RUN_DIR
"""
import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from math_dapo import compute_score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--dapo", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--prompts", type=int, default=48)
ap.add_argument("--samples", type=int, default=8)
ap.add_argument("--replicas", type=int, default=8)
ap.add_argument("--ready-timeout", type=int, default=1500)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

import pandas as pd  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(args.model)
data = pd.read_parquet(args.dapo)
order = list(range(len(data)))
random.Random(42).shuffle(order)
requests = []
for i in order[:args.prompts]:
    row = data.iloc[i]
    ids = tok.apply_chat_template(list(row["prompt"]), add_generation_prompt=True, tokenize=True)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    for s in range(args.samples):
        requests.append({"rid": f"{i}-{s}", "prompt_ids": [int(x) for x in ids],
                         "ground_truth": str(row["reward_model"]["ground_truth"])})
(out / "requests.json").write_text(json.dumps(requests))
barrier = out / "barrier"
barrier.mkdir()
procs = []
for r in range(args.replicas):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(r))
    log = open(out / f"replica{r}.log", "w")
    procs.append(subprocess.Popen([sys.executable, str(HERE / "replica.py"), "--config", args.config, "--model", args.model,
                                   "--requests", str(out / "requests.json"), "--replica", str(r), "--nrep",
                                   str(args.replicas), "--out", str(out / f"replica{r}.json"), "--barrier", str(barrier)],
                                  env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))


def reap():
    """Kill every replica's whole session: vLLM's engine-core child outlives a replica that exits with
    os._exit and would keep its GPU memory (the next timed run then finds the GPUs busy)."""
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    for p in procs:
        p.wait()


deadline = time.time() + args.ready_timeout
while len(list(barrier.glob("ready*"))) < args.replicas:
    dead = [p.returncode for p in procs if p.poll() is not None]
    if dead or time.time() > deadline:
        reap()
        print(f"replicas not ready (exits {dead})")
        sys.exit(2)
    time.sleep(1)
go = time.time()
(barrier / "go").touch()
codes = [p.wait() for p in procs]
reap()
if any(codes):
    print(f"replica exits {codes}")
    sys.exit(2)
replicas = [json.loads((out / f"replica{r}.json").read_text()) for r in range(args.replicas)]
rows = [row for rep in replicas for row in rep["rows"]]
seconds = max(rep["end"] for rep in replicas) - go
correct = sum(bool(compute_score(row["text"], row["ground_truth"])["acc"]) for row in rows)
stats = {"requests": len(rows), "batch_seconds": seconds,
         "replica_seconds": [round(rep["end"] - rep["start"], 1) for rep in replicas],
         "init_seconds": [round(rep["init_seconds"], 1) for rep in replicas],
         "output_tokens": sum(row["tokens"] for row in rows),
         "mean_tokens": sum(row["tokens"] for row in rows) / len(rows),
         "capped_fraction": sum(row["finish_reason"] == "length" for row in rows) / len(rows),
         "accuracy": correct / len(rows), "tokens_per_second": sum(row["tokens"] for row in rows) / seconds,
         "speculative_config": replicas[0]["speculative_config"],
         "spec_metrics": [rep["spec_metrics"] for rep in replicas]}
(out / "stats.json").write_text(json.dumps(stats, indent=1))
(out / "bench.json").write_text(json.dumps({"seconds": seconds}))
print(json.dumps({k: v for k, v in stats.items() if k != "spec_metrics"}))
