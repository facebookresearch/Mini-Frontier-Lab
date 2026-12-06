"""Sampler calibration on recorded-traffic prompts: generate L tokens per prompt at temperature 1 with the target's
top-20 logprobs at every sampled position; compare how often the sampled token is the target's rank-r token with the
sum of the target's rank-r probabilities (an exact sampler matches up to noise).
usage: calib_traffic.py URL TRAFFIC N L [turn]"""
import asyncio, aiohttp, json, math, sys
sys.path.insert(0, "/app/traffic"); import replay
URL, TRAFFIC, N, L = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
TURN = int(sys.argv[5]) if len(sys.argv) > 5 else 0
streams = replay.load_streams([TRAFFIC])
prompts = []
for s in streams:
    if len(prompts) >= N: break
    if TURN < replay.n_turns(s): prompts.append(replay.prompt_of(s, TURN))
async def one(session, p):
    body = {"model": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "prompt": p, "max_tokens": L, "min_tokens": L,
            "ignore_eos": True, "temperature": 1.0, "top_p": 1.0, "logprobs": 20, "return_tokens_as_token_ids": True}
    async with session.post(f"{URL}/v1/completions", json=body) as r:
        d = await r.json()
    return d["choices"][0]["logprobs"]
async def main():
    conn = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600)) as s:
        res = await asyncio.gather(*[one(s, p) for p in prompts])
    R = 6; exp = [0.0] * (R + 1); obs = [0] * (R + 1); var = [0.0] * (R + 1); n = 0
    for lp in res:
        for tok, tops in zip(lp["tokens"], lp["top_logprobs"]):
            items = sorted(tops.items(), key=lambda kv: -kv[1])
            probs = [math.exp(v) for _, v in items]
            rank = next((i for i, (k, _) in enumerate(items) if k == tok), None)
            n += 1
            for r in range(R):
                p = probs[r] if r < len(probs) else 0.0
                exp[r] += p; var[r] += p * (1 - p); obs[r] += (rank == r)
            pr = max(0.0, 1.0 - sum(probs[:R])); exp[R] += pr; var[R] += pr * (1 - pr); obs[R] += (rank is None or rank >= R)
    out = {"positions": n}
    for r in range(R + 1):
        z = (obs[r] - exp[r]) / math.sqrt(max(var[r], 1e-9))
        out[f"r{r if r < R else '6+'}"] = [round(obs[r] / n, 4), round(exp[r] / n, 4), round(z, 2)]
    print(json.dumps(out))
asyncio.run(main())
