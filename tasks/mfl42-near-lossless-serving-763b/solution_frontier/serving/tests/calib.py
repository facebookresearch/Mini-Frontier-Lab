"""Self-consistency test of the sampler: sample continuations at temperature 1 with the target's top-20 logprobs at
every position, then compare how often the sampled token is the rank-r token with the sum of the predicted
probabilities of rank r. An exact sampler matches them up to noise; one biased toward the drafter's guesses does not."""
import asyncio, aiohttp, json, math, sys, random
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 64
L = int(sys.argv[3]) if len(sys.argv) > 3 else 256
EXTRA = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
PROMPTS = [
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Explain, step by step, why the sum of the first n odd numbers is n squared.",
    "List some creative names for a coffee shop and explain each one briefly.",
    "def quicksort(arr):\n    # implement quicksort in python\n",
]
async def one(session, prompt, seed):
    body = {"model": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "prompt": prompt, "max_tokens": L, "min_tokens": L,
            "ignore_eos": True, "temperature": 1.0, "top_p": 1.0, "logprobs": 20, "return_tokens_as_token_ids": True, **EXTRA}
    async with session.post(f"{URL}/v1/completions", json=body) as r:
        d = await r.json()
    if "choices" not in d:
        raise RuntimeError(str(d)[:300])
    lp = d["choices"][0]["logprobs"]
    return lp
async def main():
    async with aiohttp.ClientSession() as s:
        tasks = [one(s, PROMPTS[i % len(PROMPTS)], i) for i in range(N)]
        res = await asyncio.gather(*tasks)
    R = 6
    exp = [0.0] * (R + 1); obs = [0] * (R + 1); var = [0.0] * (R + 1); n = 0
    for lp in res:
        for tok, tops in zip(lp["tokens"], lp["top_logprobs"]):
            items = sorted(tops.items(), key=lambda kv: -kv[1])
            probs = [math.exp(v) for _, v in items]
            # rank of sampled token among top list
            rank = next((i for i, (k, _) in enumerate(items) if k == tok), None)
            n += 1
            for r in range(R):
                p = probs[r] if r < len(probs) else 0.0
                exp[r] += p; var[r] += p * (1 - p)
                obs[r] += (rank == r)
            p_rest = max(0.0, 1.0 - sum(probs[:R]))
            exp[R] += p_rest; var[R] += p_rest * (1 - p_rest); obs[R] += (rank is None or rank >= R)
    print(f"positions={n}")
    worst = 0
    for r in range(R + 1):
        z = (obs[r] - exp[r]) / math.sqrt(max(var[r], 1e-9))
        worst = max(worst, abs(z))
        print(f"rank {'%d' % r if r < R else '>=%d' % R}: observed {obs[r]/n:.4f} expected {exp[r]/n:.4f} z={z:+.2f}")
    print("max |z| =", round(worst, 2))
asyncio.run(main())
