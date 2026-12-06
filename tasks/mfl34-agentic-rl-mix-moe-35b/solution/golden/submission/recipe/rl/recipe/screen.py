"""Screening pass of this recipe: one sample of the START checkpoint per candidate problem.

    # candidates:   build_data.py --out DIR --candidates "math_dapo:1100,math_deepmath:320,if_multi:700,if_nemotron:700"
    # serve /model-cache/start with the fixed serving flags (4 replicas + proxy on :9000: /app/dev/kit/serve.sh), then
    /workspace/verl/.venv/bin/python screen.py --candidates DIR/candidates.parquet --out DIR/screen.jsonl

For every candidate it writes one line {"env", "key", "status", "score", "tokens", "finish"}: the outcome of the
sample under the reward function of this recipe (rewards_mix.score_final) and its length. The sample is drawn like a
training rollout (temperature 1.0, top_p 1.0) with the row's own token limit (extra_info.max_tokens). The sampled text
is not kept. build_data.py --screen uses the file to drop the problems the start checkpoint already solves quickly
(all samples of such a GRPO group get the same reward, so the group gives no gradient).
Resumable: keys already in --out are skipped.
"""
import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import aiohttp
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("REWARD_LOG", "/dev/null")


def _score(data_source, text, gt_json):
    import rewards_mix
    try:
        s, status = rewards_mix.score_final(data_source, text, json.loads(gt_json))
    except Exception as e:  # a checker error counts as not solved
        s, status = 0.0, "error:" + type(e).__name__
    return float(s), status


async def one(session, sem, pool, a, r, fout, stats):
    key = r["extra_info"]["key"]
    cap = int(r["extra_info"].get("max_tokens") or a.max_tokens)
    body = {"model": a.model, "messages": [dict(m) for m in r["prompt"]], "max_tokens": min(cap, a.max_tokens),
            "temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k,
            "seed": int(hashlib.sha256(("%d|%s" % (a.seed, key)).encode()).hexdigest()[:8], 16)}
    rec = {"env": r["extra_info"]["env"], "key": key, "status": "request_failed", "score": 0.0, "tokens": 0,
           "finish": None}
    async with sem:
        for attempt in range(3):
            try:
                async with session.post(a.base + "/chat/completions", json=body) as resp:
                    txt = await resp.text()
                    if resp.status != 200:
                        rec["err"] = txt[:200]
                        await asyncio.sleep(5)
                        continue
                    j = json.loads(txt)
                    ch = j["choices"][0]
                    msg = ch.get("message") or {}
                    content = msg.get("content") or ""
                    rec["finish"] = ch.get("finish_reason")
                    rec["tokens"] = int((j.get("usage") or {}).get("completion_tokens") or 0)
                    if rec["finish"] != "stop":
                        rec["status"] = "cut" if content.strip() else "think_open"
                    else:
                        loop = asyncio.get_running_loop()
                        rec["score"], rec["status"] = await loop.run_in_executor(
                            pool, _score, r["data_source"], content, r["reward_model"]["ground_truth"])
                    rec.pop("err", None)
                    break
            except Exception as e:  # noqa: BLE001
                rec["err"] = "%s: %s" % (type(e).__name__, str(e)[:200])
                await asyncio.sleep(5)
    fout.write(json.dumps(rec) + "\n")
    fout.flush()
    stats["done"] += 1
    if stats["done"] % 100 == 0:
        print("%d / %d done, %.0f s" % (stats["done"], stats["total"], time.time() - stats["t0"]), flush=True)


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:9000/v1")
    ap.add_argument("--model", default="student")
    ap.add_argument("--max-tokens", type=int, default=26000, help="upper bound on the rows' own token limits")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--concurrency", type=int, default=512)
    ap.add_argument("--score-procs", type=int, default=24)
    a = ap.parse_args()
    rows = pd.read_parquet(a.candidates).to_dict("records")
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {json.loads(line)["key"] for line in f if line.strip() and "request_failed" not in line}
    rows = [r for r in rows if r["extra_info"]["key"] not in done]
    # interleave the environments so the long replies are spread over the run
    rows.sort(key=lambda r: hashlib.sha1(r["extra_info"]["key"].encode()).hexdigest())
    stats = {"done": 0, "total": len(rows), "t0": time.time()}
    sem = asyncio.Semaphore(a.concurrency)
    timeout = aiohttp.ClientTimeout(total=5400)
    with ProcessPoolExecutor(a.score_procs) as pool, open(a.out, "a") as fout:
        async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
            await asyncio.gather(*(one(session, sem, pool, a, r, fout, stats) for r in rows))
    print("screened %d problems in %.0f s" % (len(rows), time.time() - stats["t0"]))


if __name__ == "__main__":
    asyncio.run(main())
