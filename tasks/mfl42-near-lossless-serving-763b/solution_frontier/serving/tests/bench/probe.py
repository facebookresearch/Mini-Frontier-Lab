#!/usr/bin/env python3
"""Quick latency probes: N concurrent requests with random token prompts of length P generating G tokens.
Reports TTFT and TPOT stats and total time."""
import argparse, asyncio, json, random, time, statistics as st
import aiohttp

async def one(session, url, model, prompt, gen, extra):
    body = {"model": model, "prompt": prompt, "max_tokens": gen, "min_tokens": gen, "ignore_eos": True,
            "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True,
            "temperature": 1.0, "top_p": 1.0, **extra}
    t0 = time.monotonic(); tf = None; n = 0
    async with session.post(url + "/v1/completions", json=body) as r:
        buf = b""
        async for chunk in r.content.iter_any():
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data:"): continue
                d = line[5:].strip()
                if d == b"[DONE]": continue
                m = json.loads(d)
                for ch in m.get("choices") or []:
                    ids = ch.get("token_ids") or []
                    if ids and tf is None: tf = time.monotonic()
                    n += len(ids)
    te = time.monotonic()
    return tf - t0, (te - tf) / max(1, n - 1), n, te - t0

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    ap.add_argument("-n", type=int, default=1)
    ap.add_argument("-p", type=int, default=256)
    ap.add_argument("-g", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", default="{}")
    ap.add_argument("--text", action="store_true", help="use natural-ish text prompts")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    prompts = []
    for i in range(a.n):
        prompts.append([0] + [rng.randrange(1000, 120000) for _ in range(a.p - 1)])
    conn = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600)) as s:
        t0 = time.monotonic()
        res = await asyncio.gather(*[one(s, a.url, a.model, p, a.g, json.loads(a.extra)) for p in prompts])
        T = time.monotonic() - t0
    ttft = sorted(r[0] for r in res); tpot = sorted(r[1] for r in res)
    print(json.dumps({"n": a.n, "p": a.p, "g": a.g, "total_s": round(T, 3),
        "ttft_p50": round(st.median(ttft), 4), "ttft_max": round(ttft[-1], 4),
        "tpot_p50_ms": round(1000 * st.median(tpot), 3), "tpot_max_ms": round(1000 * tpot[-1], 3),
        "tok_s": round(sum(r[2] for r in res) / T, 1)}))

if __name__ == "__main__":
    asyncio.run(main())
