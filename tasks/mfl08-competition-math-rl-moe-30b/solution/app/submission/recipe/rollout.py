"""One persistent vLLM engine; jobs specify exact parquet row offsets and a policy.

Several engines share one job directory (see sampler.sh): three TP2 BF16 engines during the warm start, five single-GPU
FP8-expert engines during RL. An engine claims the first job file in name order (evaluation jobs sort before rollouts)."""
import argparse
import json
import os
import pickle
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from data import BASE, DATA, answer


BATCH_RNG = False


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj) + "\n")
    tmp.replace(path)


def run_job(llm, tokenizer, tables, job, root):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    ids = job["ids"]
    split = job["split"]
    is_rl = job["kind"] == "rl"
    params, prompts, groups = [], [], []
    for j, row_id in enumerate(ids):
        row = tables[split][row_id]
        no_think = job.get("template", "mixed") == "disabled" or (
            job.get("template", "mixed") == "mixed" and (row_id + job["seed"]) % int(job.get("mix", 4)) == 0)
        rendering = {"enable_thinking": False} if no_think else {}
        if job.get("scratchpad_probe"):
            # Answer-blind exploration, used only for generating auxiliary training-set probes.
            # Keep all substantive reasoning in the model's own sampled continuation.
            rendered = tokenizer.apply_chat_template(row["prompt"], tokenize=False,
                add_generation_prompt=True, **rendering)
            prompt_ids = tokenizer.encode(rendered+"<think>\n",add_special_tokens=False)
        else:
            prompt_ids = tokenizer.apply_chat_template(row["prompt"], tokenize=True,
                add_generation_prompt=True, **rendering)
        group = {"row": row_id, "prompt": np.array(prompt_ids, dtype=np.int32),
                 "truth": row["reward_model"]["ground_truth"], "samples": [], "disabled": no_think}
        groups.append(group)
        prompts.append({"prompt_token_ids": prompt_ids})
        stop_ids = [tokenizer.convert_tokens_to_ids("<|im_end|>")] if job["kind"] != "eval" else []
        # With --batch-rng the engine draws all sequences of a step from its own generator in one call
        # (vLLM's per-request generators are filled one request at a time on every decode step).
        params.append(SamplingParams(n=job["n"], temperature=job["temp"], top_p=job.get("top_p",1.0),
            seed=None if BATCH_RNG else job["seed"] + 10007*j, max_tokens=job["length"], stop_token_ids=stop_ids,
            detokenize=False, logprobs=0 if is_rl else None, flat_logprobs=True,
            output_kind=RequestOutputKind.FINAL_ONLY))
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    tokens_done = hit = boxed = ended = total = 0
    for group, request in zip(groups, outputs, strict=True):
        for res in sorted(request.outputs, key=lambda s: s.index):
            tok = np.asarray(res.token_ids, dtype=np.int32)
            text = tokenizer.decode(tok, skip_special_tokens=True)
            strict = answer(text)
            flex = answer(text, allow_box=True)
            sample = {"tokens": tok, "pred": strict, "flex": flex, "finish": res.finish_reason}
            if is_rl:
                lp = res.logprobs
                if len(lp.logprobs) == len(tok):
                    assert np.array_equal(lp.token_ids, tok)
                    sample["logp"] = np.asarray(lp.logprobs, dtype=np.float16)
                else:
                    sample["logp"] = np.asarray([p[int(k)].logprob for p,k in zip(lp,tok,strict=True)], dtype=np.float16)
            group["samples"].append(sample)
            hit += strict == group["truth"]
            boxed += flex == group["truth"]
            ended += res.finish_reason == "stop"
            tokens_done += len(tok)
            total += 1
    sec = time.perf_counter() - t0
    assert split == "train" or job["kind"] == "eval", "development panels are evaluation-only"
    # In a shared sampler pool the job names its own run directory ("root") and output stem ("out").
    out = Path(job.get("root", root)) / ("eval" if job["kind"] == "eval" else "rollouts") / (job.get("out", job["name"]) + ".pkl")
    tmp = out.with_suffix(".part")
    with tmp.open("wb") as f:
        pickle.dump({"job": job, "groups": groups}, f, protocol=5)
    tmp.replace(out)
    metrics = {"name":job["name"], "split":split, "policy":job.get("policy"), "prompts":len(ids),
        "completions":total, "strict_correct":hit, "flex_correct":boxed, "stopped":ended,
        "tokens":tokens_done, "seconds":round(sec,2), "tokens_per_s":round(tokens_done/sec,1)}
    atomic_json(out.with_suffix(".json"), metrics)
    print("RESULT", json.dumps(metrics), flush=True)


def job_stream(queue):
    """Every sampler claims the first waiting job (sorted by name) from one shared directory."""
    while True:
        for candidate in sorted(queue.glob("*.json")):
            claim = candidate.with_suffix(f".working-{os.getpid()}")
            try:
                candidate.rename(claim)
            except FileNotFoundError:
                continue
            yield claim, json.loads(claim.read_text())
            break
        else:
            time.sleep(0.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--queue", default="queue")
    p.add_argument("--max-model-len", type=int, default=12288)
    p.add_argument("--max-num-seqs", type=int, default=384)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p.add_argument("--model", default=str(BASE), help="sampler weights: the base, or the block-FP8 expert cache")
    p.add_argument("--batch-rng", action="store_true", help="no per-request seeds: one batched random draw per step")
    p.add_argument("--seed", type=int, default=740, help="engine seed; with --batch-rng every engine needs its own")
    a = p.parse_args()
    global BATCH_RNG
    BATCH_RNG = a.batch_rng
    from transformers import AutoTokenizer
    from vllm import LLM
    import pyarrow.parquet as pq
    tables = {split:pq.read_table(DATA / (split + ".parquet")).to_pylist() for split in ["train","dev"]}
    # AIME 2024 is an evaluation-only panel. Jobs with this split must have kind == "eval".
    from data import PREFIX, SUFFIX
    tables["aime24"] = [{"prompt":[{"role":"user","content":f"{PREFIX}\n\n{r['problem']}\n\n{SUFFIX}"}],
                         "reward_model":{"ground_truth":str(int(r["answer"]))}}
                        for r in map(json.loads,Path("/app/tasks/aime24/aime2024.jsonl").read_text().splitlines())]
    tok = AutoTokenizer.from_pretrained(BASE)
    llm = LLM(model=a.model, tokenizer=str(BASE), tensor_parallel_size=a.tp, dtype="bfloat16",
        max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs, max_num_batched_tokens=6144,
        gpu_memory_utilization=a.gpu_memory_utilization, seed=a.seed, distributed_executor_backend="mp", worker_extension_cls="weights.DenseUpdate",
        compilation_config={"cudagraph_capture_sizes":[c for c in [1,4,8,16,32,64,96,128,192,256,320,384,448,512,640,768] if c<=a.max_num_seqs]},
        generation_config="vllm", enable_prefix_caching=True, disable_log_stats=True)
    current = (None,1.0)
    queue = a.root / a.queue
    print("ENGINE_LAYOUT",json.dumps({"tp":a.tp,"devices":os.environ.get("CUDA_VISIBLE_DEVICES",""),"model":a.model,
        "max_num_seqs":a.max_num_seqs,"batch_rng":a.batch_rng,"seed":a.seed,"max_model_len":a.max_model_len,"moe_configs":os.environ.get("VLLM_TUNED_CONFIG_FOLDER","")}),flush=True)
    print("Engine ready", flush=True)
    for path, job in job_stream(queue):
        if job.get("quit"):
            if path is not None:
                path.unlink()
            break
        try:
            behavior=(job.get("policy"),float(job.get("policy_temperature",1.0)))
            if behavior != current:
                assert behavior[0] is not None
                from weights import load_for_sampling
                count=load_for_sampling(llm,*behavior)
                assert all(n > 0 for n in count)
                assert llm.reset_prefix_cache()
                current = behavior
            elif job.get("reset_cache"):
                assert llm.reset_prefix_cache()
            print("GENERATE",job["name"],"weights",current[0],"policy temperature",current[1],flush=True)
            run_job(llm, tok, tables, job, a.root)
            if path is not None:
                path.unlink()
        except Exception:
            # Leave the claim in place; the supervising shell loop requeues it and restarts the engine.
            (a.root / "logs" / f"rollout-error-{os.getpid()}.txt").write_text(traceback.format_exc())
            raise
    llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
