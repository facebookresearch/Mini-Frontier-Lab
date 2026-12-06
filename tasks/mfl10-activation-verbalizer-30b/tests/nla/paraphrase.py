"""Grader paraphrase step: a held-out open model rewrites each (already tail-deleted) explanation.

Served with vLLM's OpenAI server; default DeepSeek-V4-Flash-0731 (pinned) at tensor parallel 8, thinking off.
    python3 paraphrase.py --model M --name dsv4flash --src expl_X.jsonl --dst expl_X_para.jsonl --data D [--seed S]
    python3 paraphrase.py --model M --jobs "D1:src1:dst1,D2:src2:dst2" [--seed S]   (one server for several files)
Rows in: {id, text|summary}; rows out: {id, text, source_words, finish}.
"""
import argparse
import asyncio
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import aiohttp

from common import log

INSTRUCTION = ("Rewrite the following notes in your own words. Keep every piece of information, including any "
               "uncertainty, but change the wording and sentence structure and you may reorder the points. Do not add "
               "anything, do not explain, do not quote the original wording. Reply with the rewritten notes only.\n\n"
               "Notes:\n{x}")


async def one(session, sem, url, name, row, temperature, seed, max_tokens, results):
    text = row.get("text", row.get("summary", ""))
    if not text.strip():
        results[row["id"]] = {"id": row["id"], "text": "", "source_words": 0, "finish": "empty"}
        return
    body = {"model": name, "messages": [{"role": "user", "content": INSTRUCTION.format(x=text)}], "max_tokens": max_tokens,
            "temperature": temperature, "seed": seed * 1000003 + row["id"],
            "chat_template_kwargs": {"thinking": False, "enable_thinking": False}}
    async with sem:
        err = ""
        for attempt in range(4):
            try:
                async with session.post(url, json=body, timeout=aiohttp.ClientTimeout(total=600)) as r:
                    j = await r.json()
                msg = j["choices"][0]["message"]
                results[row["id"]] = {"id": row["id"], "text": (msg.get("content") or "").strip(),
                                      "source_words": len(text.split()), "finish": j["choices"][0].get("finish_reason")}
                return
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:200]}"
                await asyncio.sleep(2 + 5 * attempt)
        results[row["id"]] = {"id": row["id"], "text": "", "source_words": len(text.split()), "finish": "error", "error": err}


async def run(rows, url, name, concurrency, temperature, seed, max_tokens):
    sem = asyncio.Semaphore(concurrency)
    results = {}
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:  # default limit is 100 connections
        await asyncio.gather(*(one(s, sem, url, name, r, temperature, seed, max_tokens, results) for r in rows))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default="paraphraser")
    ap.add_argument("--data")
    ap.add_argument("--src")
    ap.add_argument("--dst")
    ap.add_argument("--jobs", default=None, help="comma-separated DIR:SRC:DST triples served by one vLLM server")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--dp", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--concurrency", type=int, default=512)
    ap.add_argument("--extra", default="--kv-cache-dtype fp8")
    args = ap.parse_args()
    jobs = [tuple(j.split(":")) for j in args.jobs.split(",")] if args.jobs else [(args.data, args.src, args.dst)]
    d = Path(jobs[0][0])
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    cmd = ["vllm", "serve", args.model, "--served-model-name", args.name, "--port", "8001", "--tensor-parallel-size",
           str(args.tp), "--data-parallel-size", str(args.dp), "--max-model-len", "8192", "--gpu-memory-utilization", "0.90",
           "--trust-remote-code"] + args.extra.split()
    server = subprocess.Popen(cmd, env=env, stdout=open(d / f"vllm_{args.name}.log", "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while True:
        if server.poll() is not None:
            raise SystemExit(f"vLLM exited {server.returncode}; see vllm_{args.name}.log")
        try:
            urllib.request.urlopen("http://127.0.0.1:8001/health", timeout=5)
            break
        except Exception:  # noqa: BLE001
            if time.time() - t0 > 3000:
                server.kill()
                raise SystemExit("vLLM not ready in 50 min")
            time.sleep(10)
    ready = time.time() - t0
    log(f"{args.name} ready in {ready:.0f} s")
    try:
        for jd, src, dst in jobs:
            jd = Path(jd)
            rows = [json.loads(l) for l in open(jd / src)]
            t1 = time.time()
            res = asyncio.run(run(rows, "http://127.0.0.1:8001/v1/chat/completions", args.name, args.concurrency,
                                  args.temperature, args.seed, args.max_tokens))
            dt = time.time() - t1
            with open(jd / dst, "w") as f:
                for r in rows:
                    f.write(json.dumps(res[r["id"]]) + "\n")
            out = list(res.values())
            stats = {"paraphraser": args.model, "src": str(jd / src), "n": len(out), "n_nonempty": sum(bool(v["text"]) for v in out),
                     "finish": {k: sum(v["finish"] == k for v in out) for k in {v["finish"] for v in out}},
                     "words_in": sum(v["source_words"] for v in out), "words_out": sum(len(v["text"].split()) for v in out),
                     "server_ready_sec": round(ready, 1), "seconds": round(dt, 1), "seed": args.seed,
                     "temperature": args.temperature}
            json.dump(stats, open(jd / (dst + ".stats.json"), "w"), indent=1)
            log(json.dumps(stats))
    finally:
        server.terminate()
        try:
            server.wait(120)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
