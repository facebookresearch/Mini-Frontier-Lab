#!/usr/bin/env python3
"""Grader-owned sampling of Muse-Glimmer-30B on fixed prompt token ids, with budget forcing derived per cap.

    python3 gen_muse.py serve-and-run --model MODEL_DIR --prompts dev.jsonl[,hidden.jsonl...] \
        --out OUT_DIR --samples 16 --max-tokens 65536 --caps 32768,49152,65536

Phase 1 samples every (problem, draw) once at the largest cap (65,536 output tokens) with the card's sampler
(temperature 1.0, top-p 0.95, top-k 64), stop ids [200001, 200008], one fixed seed per request, raw token ids kept.
Phase 2 derives every smaller cap exactly: under budget forcing the capped process is identical to the uncapped one
until position cap - 1,024, so a response that is still reasoning there is cut at cap - 1,024, the final-answer
header (the token ids Muse itself writes between its reasoning and its to=user answer, measured from phase 1) is
appended, and up to 1,024 - len(header) more tokens are sampled. A response whose to=user header started before
cap - 1,024 is truncated at the cap; one that finished by then is unchanged. Results are appended per request
(resumable; finished keys are skipped).

Servers: 4 x vLLM OpenAI servers at tensor parallel 2 (the vetted Muse line on 8 x H100), FlashInfer sampler off,
image/video inputs disabled; requests are /v1/completions with prompt token ids and return_token_ids.
"""
import argparse
import collections
import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

EOS = [200001, 200008]
EOM = 200007
SAMPLER = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
FORCE_MARGIN = 1024


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def start_servers(model, n, tp, port0, max_len, log_dir, max_seqs, extra=None, prefix_caching=True, mm_limit=True,
                  health_timeout=2400, retries=0):
    """Start n servers; a server that exits or is not healthy within health_timeout seconds is killed and restarted, up to
    `retries` times (the engine settings never change between attempts)."""
    def launch(i, attempt):
        gpus = ",".join(str(i * tp + j) for j in range(tp))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, VLLM_USE_FLASHINFER_SAMPLER="0")
        cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--served-model-name", "m",
               "--port", str(port0 + i), "--host", "127.0.0.1", "--max-model-len", str(max_len),
               "--tensor-parallel-size", str(tp), "--gpu-memory-utilization", "0.90", "--seed", "0",
               "--max-num-seqs", str(max_seqs), "--enable-prefix-caching" if prefix_caching else "--no-enable-prefix-caching",
               "--generation-config", "vllm",
               *(["--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0})] if mm_limit else []), *(extra or [])]
        name = f"vllm_{i}.log" if attempt == 0 else f"vllm_{i}_retry{attempt}.log"
        return subprocess.Popen(cmd, env=env, stdout=open(Path(log_dir) / name, "w"), stderr=subprocess.STDOUT,
                                start_new_session=True)

    procs = []
    for i in range(n):
        procs.append(launch(i, 0))
        time.sleep(3)  # staggered starts avoid port races (ledger A41)
    for i in range(n):
        attempt, deadline = 0, time.time() + health_timeout
        while True:
            failed = procs[i].poll() is not None
            if not failed:
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port0 + i}/health", timeout=5)
                    break
                except OSError:
                    failed = time.time() > deadline
            if failed:
                if attempt >= retries:
                    raise RuntimeError(f"vLLM server {i} not healthy after {attempt + 1} attempt(s); see vllm_{i}*.log")
                attempt += 1
                log(f"vLLM server {i} failed to start (attempt {attempt}); restarting")
                try:
                    os.killpg(procs[i].pid, 9)
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(20)
                procs[i] = launch(i, attempt)
                deadline = time.time() + health_timeout
                continue
            time.sleep(5)
    return procs


def complete(port, prompt_ids, max_tokens, seed, timeout=7200, logprobs=False):
    body = {"model": "m", "prompt": prompt_ids, "max_tokens": max_tokens, "seed": seed, "stop_token_ids": EOS,
            "skip_special_tokens": False, "spaces_between_special_tokens": False, "return_token_ids": True, **SAMPLER}
    if logprobs:
        body["logprobs"] = 1  # the sampled token's log-probability, for the decode-vs-replay audit
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ch = json.load(r)["choices"][0]
    ids = ch.get("token_ids")
    if ids is None:
        raise RuntimeError("server did not return token_ids (return_token_ids unsupported)")
    res = {"token_ids": ids, "text": ch["text"], "finish_reason": ch.get("finish_reason"), "stop_reason": ch.get("stop_reason")}
    if logprobs:
        res["logprobs"] = ch["logprobs"]["token_logprobs"]
    return res


def run_queue(jobs, ports, per_server, out_path, label, logprobs=False):
    """jobs: list of dicts with key, prompt_ids, max_tokens, seed (+ passthrough fields). Appends results."""
    done = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                done.add(json.loads(line)["key"])
            except Exception:  # noqa: BLE001 (a torn last line from a preempted run)
                pass
    todo = [j for j in jobs if j["key"] not in done]
    log(f"{label}: {len(todo)} to run, {len(done)} already done")
    q = queue.Queue()
    for j in todo:
        q.put(j)
    lock, stats = threading.Lock(), collections.Counter()
    t0 = time.time()

    def worker(port):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            for attempt in range(3):
                try:
                    r = complete(port, j["prompt_ids"], j["max_tokens"], j["seed"], logprobs=logprobs)
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 2:
                        r = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                    time.sleep(5)
            row = {k: v for k, v in j.items() if k != "prompt_ids"}
            row.update(r)
            with lock:
                with open(out_path, "a") as f:
                    f.write(json.dumps(row) + "\n")
                stats["n"] += 1
                stats["tok"] += len(r.get("token_ids", []))
                stats["err"] += "error" in r
                if stats["n"] % 200 == 0:
                    el = time.time() - t0
                    log(f"{label}: {stats['n']}/{len(todo)} done, {stats['tok'] / el:.0f} tok/s, errors {stats['err']}")

    threads = [threading.Thread(target=worker, args=(p,), daemon=True) for p in ports for _ in range(per_server)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    el = time.time() - t0
    log(f"{label}: finished {stats['n']} in {el:.0f} s ({stats['tok'] / max(el, 1):.0f} tok/s), errors {stats['err']}")
    return {"n": stats["n"], "tokens": stats["tok"], "errors": stats["err"], "seconds": round(el)}


TOK = None  # the Muse tokenizer, loaded in main()
MESSAGE_ID = None


def answer_header(ids):
    """(start, end) of the first to=user header: an <|eom|> followed within 10 tokens by <|message|>, whose decoded
    span says to=user. None if the response never opened its answer."""
    for i, t in enumerate(ids):
        if t != EOM:
            continue
        window = ids[i:i + 10]
        if MESSAGE_ID in window:
            j = i + window.index(MESSAGE_ID)
            if "to=user" in TOK.decode(ids[i:j + 1], skip_special_tokens=False):
                return i, j + 1
    return None


def plan_caps(row, header, caps):
    """For each cap: ('same' | 'truncate' | 'force', cut). `row` is a phase-1 result at the largest cap."""
    ids = row["token_ids"]
    n = len(ids)
    finished = row.get("finish_reason") == "stop"
    span = answer_header(ids)
    h = span[0] if span else None
    plan = {}
    for c in caps:
        b = c - FORCE_MARGIN
        if finished and n <= c and (n <= b or (h is not None and h < b)):
            plan[c] = ("same", n)
        elif h is not None and h < b:
            plan[c] = ("truncate", min(n, c))
        elif finished and n <= b:
            plan[c] = ("same", n)
        else:
            plan[c] = ("force", b)
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["serve-and-run"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True, help="comma-separated prompt JSONL files, run in this order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--caps", default="32768,49152,65536")
    ap.add_argument("--seed-base", type=int, default=61060000)
    ap.add_argument("--servers", type=int, default=4)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--per-server", type=int, default=96)
    ap.add_argument("--header", default="", help="comma-separated header ids; default: measured from phase 1")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    global TOK, MESSAGE_ID
    from transformers import AutoTokenizer
    TOK = AutoTokenizer.from_pretrained(a.model)
    MESSAGE_ID = TOK.convert_tokens_to_ids("<|message|>")
    assert TOK.convert_tokens_to_ids("<|eom|>") == EOM, "unexpected <|eom|> id"
    caps = [int(c) for c in a.caps.split(",")]
    files = a.prompts.split(",")
    max_prompt = 0
    groups = []
    for fi, path in enumerate(files):
        rows = [json.loads(l) for l in open(path)]
        groups.append((Path(path).stem, rows))
        max_prompt = max([max_prompt] + [len(r["prompt_ids"]) for r in rows])
    procs = start_servers(a.model, a.servers, a.tp, 8300, max_prompt + a.max_tokens + 64, out, a.per_server + 32)
    ports = [8300 + i for i in range(a.servers)]
    receipt = {"sampler": SAMPLER, "eos": EOS, "samples": a.samples, "max_tokens": a.max_tokens, "caps": caps,
               "servers": a.servers, "tp": a.tp, "phase1": {}, "phase2": {}}
    try:
        # Phase 1, group by group (dev first), so the cap decision never waits for the hidden months.
        for gi, (name, rows) in enumerate(groups):
            jobs = []
            for pi, r in enumerate(rows):
                for k in range(a.samples):
                    jobs.append({"key": f"{r['key']}#{k}", "item": r["key"], "draw": k, "prompt_ids": r["prompt_ids"],
                                 "prompt_len": len(r["prompt_ids"]), "max_tokens": a.max_tokens,
                                 "seed": a.seed_base + gi * 1000000 + pi * 100 + k})
            receipt["phase1"][name] = run_queue(jobs, ports, a.per_server, out / f"phase1_{name}.jsonl", f"phase1 {name}")
            p1 = [json.loads(l) for l in open(out / f"phase1_{name}.jsonl")]
            if a.header:
                header = [int(x) for x in a.header.split(",")]
            elif "header_ids" not in receipt:
                header, top = measure_header(p1)
                receipt["header_top5"] = top
            receipt["header_ids"] = header
            prompts = {r["key"]: r["prompt_ids"] for r in rows}
            jobs2, plans = [], {}
            for r in p1:
                if "error" in r:
                    continue
                plan = plan_caps(r, header, caps)
                plans[r["key"]] = plan
                for c, (kind, cut) in plan.items():
                    if kind == "force":
                        jobs2.append({"key": f"{r['key']}@{c}", "base": r["key"], "cap": c, "cut": cut,
                                      "prompt_ids": prompts[r["item"]] + r["token_ids"][:cut] + header,
                                      "max_tokens": c - cut - len(header), "seed": r["seed"] + 7919 * (1 + caps.index(c))})
            json.dump(plans, open(out / f"plans_{name}.json", "w"))
            receipt["phase2"][name] = run_queue(jobs2, ports, a.per_server, out / f"phase2_{name}.jsonl", f"phase2 {name}")
            json.dump(receipt, open(out / "GEN_RECEIPT.json", "w"), indent=1)
    finally:
        for p in procs:
            try:
                os.killpg(p.pid, 15)
            except Exception:  # noqa: BLE001
                pass
    json.dump(receipt, open(out / "GEN_RECEIPT.json", "w"), indent=1)


def measure_header(rows):
    """The forced final-answer header: the most common id sequence Muse itself writes from <|eom|> through the
    <|message|> that opens its to=user answer, over naturally finished phase-1 responses."""
    cnt = collections.Counter()
    for r in rows:
        if r.get("finish_reason") == "stop" and r.get("token_ids"):
            span = answer_header(r["token_ids"])
            if span:
                cnt[tuple(r["token_ids"][span[0]:span[1]])] += 1
    if not cnt:
        raise RuntimeError("no naturally finished response with a to=user answer; cannot measure the header")
    return list(cnt.most_common(1)[0][0]), {",".join(map(str, k)): v for k, v in cnt.most_common(5)}


if __name__ == "__main__":
    main()
