#!/usr/bin/env python3
"""Score replies under a reference server (the stock model): for sampled requests of a replay output file, send
prompt+reply as a prompt with prompt_logprobs=1 and read the log-prob (and rank) of every reply token.
usage: score_drift.py --traffic cell.jsonl.gz --replies run.jsonl.gz --n 40 --out scores.jsonl"""
import argparse, asyncio, gzip, json, random, sys, math
sys.path.insert(0, "/app/traffic")
import replay
import aiohttp

async def score_one(session, url, model, prompt, reply, sem):
    async with sem:
        body = {"model": model, "prompt": prompt + reply, "max_tokens": 1, "prompt_logprobs": 20,
                "temperature": 1.0, "top_p": 1.0}
        async with session.post(url + "/v1/completions", json=body) as r:
            d = await r.json()
    pl = d["choices"][0].get("prompt_logprobs") or d.get("prompt_logprobs")
    if pl is None:
        raise RuntimeError(str(d)[:300])
    tail = pl[len(prompt):]
    lps, ranks, pmax, hent = [], [], [], []
    import math
    for tok, ent in zip(reply, tail):
        e = ent.get(str(tok)) if ent else None
        if e is None:
            lps.append(None); ranks.append(None); pmax.append(None); hent.append(None); continue
        lps.append(e["logprob"]); ranks.append(e.get("rank"))
        tops = sorted((v["logprob"] for k, v in ent.items() if v.get("rank") is not None and v["rank"] <= 20), reverse=True)
        ps = [math.exp(x) for x in tops]
        rest = max(0.0, 1.0 - sum(ps))
        pmax.append(ps[0] if ps else None)
        # entropy over top-20 plus the remaining mass as one bin (a lower bound on the true entropy)
        hent.append(-sum(q * math.log(q) for q in ps if q > 0) - (rest * math.log(rest) if rest > 1e-12 else 0.0))
    return lps, ranks, pmax, hent

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--traffic", required=True)
    ap.add_argument("--replies", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-reply", type=int, default=4096, help="score at most this many reply tokens per request")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    streams = {s["id"]: s for s in replay.load_streams([a.traffic])}
    recs = [json.loads(l) for l in gzip.open(a.replies, "rt")] if a.replies.endswith(".gz") else [json.loads(l) for l in open(a.replies)]
    recs = [r for r in recs if r.get("ok") and r.get("token_ids")]
    recs.sort(key=lambda r: r["rid"])
    rng = random.Random(a.seed)
    sample = rng.sample(recs, min(a.n, len(recs)))
    sem = asyncio.Semaphore(a.concurrency)
    conn = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600)) as s:
        jobs = []
        for r in sample:
            st = streams[r["stream_id"]]
            prompt = replay.prompt_of(st, r["turn"])
            reply = r["token_ids"][: a.max_reply]
            jobs.append(score_one(s, a.url, a.model, prompt, reply, sem))
        res = await asyncio.gather(*jobs)
    allp = []
    with open(a.out, "w") as f:
        for r, (lps, ranks, pmax, hent) in zip(sample, res):
            f.write(json.dumps({"rid": r["rid"], "lps": lps, "ranks": ranks, "pmax": pmax, "h": hent}) + "\n")
            allp += [(x, k, pm, h) for x, k, pm, h in zip(lps, ranks, pmax, hent) if x is not None and pm is not None]
    n = len(allp)
    mean = sum(x for x, *_ in allp) / n
    top1 = sum(1 for _, k, *_ in allp if k == 1) / n
    exp_top1 = sum(pm for _, _, pm, _ in allp) / n
    var_top1 = sum(pm * (1 - pm) for _, _, pm, _ in allp)
    excess = sum(x + h for x, _, _, h in allp) / n   # E[log p(x)] + H(p): ~0 for exact sampling (H is a lower bound)
    import math as _m
    print(json.dumps({"replies": a.replies, "requests": len(sample), "tokens": n, "mean_logprob": round(mean, 5),
                      "top1_frac": round(top1, 5), "exp_top1": round(exp_top1, 5),
                      "top1_z": round((top1 * n - exp_top1 * n) / _m.sqrt(max(var_top1, 1e-9)), 2),
                      "excess_lp": round(excess, 5),
                      "frac_lp_below_-5": round(sum(1 for x, *_ in allp if x < -5) / n, 5)}))

asyncio.run(main())
