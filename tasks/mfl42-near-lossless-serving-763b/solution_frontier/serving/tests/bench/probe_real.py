#!/usr/bin/env python3
"""Decode probe with real prompts from the recorded reasoning traffic: N concurrent requests, G tokens each."""
import argparse, asyncio, json, gzip, time, statistics as st, sys
sys.path.insert(0, "/app/traffic"); import replay
import aiohttp
sys.path.insert(0, "/app/work/bench"); from probe import one
async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    ap.add_argument("-n", type=int, default=8); ap.add_argument("-g", type=int, default=512)
    ap.add_argument("--traffic", default="/app/traffic/reasoning.jsonl.gz"); ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--extra", default="{}")
    a = ap.parse_args()
    streams = replay.load_streams([a.traffic])
    prompts = [replay.prompt_of(s, 0) for s in streams[a.skip:a.skip + a.n]]
    while len(prompts) < a.n: prompts += prompts[: a.n - len(prompts)]
    conn = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600)) as s:
        t0 = time.monotonic()
        res = await asyncio.gather(*[one(s, a.url, a.model, p, a.g, json.loads(a.extra)) for p in prompts])
        T = time.monotonic() - t0
    ttft = sorted(r[0] for r in res); tpot = sorted(r[1] for r in res)
    print(json.dumps({"n": a.n, "g": a.g, "total_s": round(T, 3), "ttft_p50": round(st.median(ttft), 4),
        "tpot_p50_ms": round(1000 * st.median(tpot), 3), "tpot_max_ms": round(1000 * tpot[-1], 3),
        "tok_s": round(sum(r[2] for r in res) / T, 1)}))
asyncio.run(main())
