"""Source-support judge (after Lek et al., arXiv 2609.33702): split each explanation into atomic claims about the source
text and label them SUPPORTED / CONTRADICTED / UNSUPPORTED / NOT_ASSESSED (future-text predictions and claims about the
model's internal processing are not assessed). Assertion Risk = (contradicted + unsupported) / assessed claims.
Served with vLLM (the task grader uses Qwen3.6-35B-A3B, thinking off), one server for several explanation files.
    python3 judge_claims.py --model M --data SET_DIR --names start_r3,r2_source_s100 --n 1000 [--seed 0]
Reads SET_DIR/expl_<name>_raw.jsonl (unprocessed AV outputs) and the examples' decoded context prefix; writes
SET_DIR/judge_<name>.jsonl and judge_summary.json. The same test documents are judged for every name.
"""
import argparse
import asyncio
import json
import os
import random
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import aiohttp

from common import log

PROMPT = """You check claims against a source text.

Source text (the text a language model had read so far):
<source>
{src}
</source>

Explanation (someone's description of what the language model was representing at the end of the source text):
<explanation>
{expl}
</explanation>

Split the explanation into its distinct atomic claims about the source text. Label each claim:
- SUPPORTED: stated in or reasonably entailed by the source text (quote the evidence);
- CONTRADICTED: incompatible with the source text (quote the evidence);
- UNSUPPORTED: a specific claim about the source text that the source does not contain;
- NOT_ASSESSED: predictions about text that comes after the source, or claims about the model's internal processing.
Reply with JSON only: {{"claims": [{{"claim": "...", "verdict": "SUPPORTED|CONTRADICTED|UNSUPPORTED|NOT_ASSESSED", "evidence": "..."}}]}}"""


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        claims = json.loads(m.group(0)).get("claims", [])
    except Exception:  # noqa: BLE001
        return None
    out = {"SUPPORTED": 0, "CONTRADICTED": 0, "UNSUPPORTED": 0, "NOT_ASSESSED": 0}
    for c in claims:
        v = str(c.get("verdict", "")).upper().strip()
        if v in out:
            out[v] += 1
    return out


async def one(session, sem, url, name, key, src, expl, results, seed, max_tokens):
    body = {"model": name, "messages": [{"role": "user", "content": PROMPT.format(src=src, expl=expl)}],
            "max_tokens": max_tokens, "temperature": 0.0, "seed": seed,
            "chat_template_kwargs": {"thinking": False, "enable_thinking": False}}
    async with sem:
        for attempt in range(3):
            try:
                async with session.post(url, json=body, timeout=aiohttp.ClientTimeout(total=600)) as r:
                    j = await r.json()
                text = j["choices"][0]["message"].get("content") or ""
                results[key] = {"counts": parse(text), "raw": text[:4000]}
                return
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:200]}"
                await asyncio.sleep(2 + 5 * attempt)
        results[key] = {"counts": None, "error": err}


async def run(items, url, name, seed, max_tokens):
    sem = asyncio.Semaphore(256)
    results = {}
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        await asyncio.gather(*(one(s, sem, url, name, k, src, ex, results, seed, max_tokens) for k, src, ex in items))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--names", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--dp", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--extra", default="--kv-cache-dtype fp8")
    args = ap.parse_args()
    d = Path(args.data)
    ex = [json.loads(l) for l in open(d / "examples.jsonl")]
    test = [e for e in ex if e["split"] == "test"]
    random.Random(args.seed).shuffle(test)
    test = test[: args.n]
    items = []
    for name in args.names.split(","):
        expl = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(d / f"expl_{name}_raw.jsonl")}
        for e in test:
            src = e.get("prefix") or ""
            items.append(((name, e["id"]), src[-6000:], expl[e["id"]]))
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    server = subprocess.Popen(["vllm", "serve", args.model, "--served-model-name", "judge", "--port", "8002",
                               "--tensor-parallel-size", str(args.tp), "--data-parallel-size", str(args.dp),
                               "--max-model-len", "8192", "--gpu-memory-utilization", "0.90", "--trust-remote-code"]
                              + args.extra.split(),
                              env=env, stdout=open(d / "vllm_judge.log", "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while True:
        if server.poll() is not None:
            raise SystemExit("judge server exited; see vllm_judge.log")
        try:
            urllib.request.urlopen("http://127.0.0.1:8002/health", timeout=5)
            break
        except Exception:  # noqa: BLE001
            if time.time() - t0 > 3000:
                server.kill()
                raise SystemExit("judge not ready")
            time.sleep(10)
    log(f"judge ready in {time.time() - t0:.0f} s; {len(items)} items")
    try:
        res = asyncio.run(run(items, "http://127.0.0.1:8002/v1/chat/completions", "judge", args.seed, args.max_tokens))
    finally:
        server.terminate()
        try:
            server.wait(120)
        except subprocess.TimeoutExpired:
            server.kill()
    summary = {"judge": args.model, "n_docs": len(test), "seed": args.seed}
    for name in args.names.split(","):
        rows = [(k[1], v) for k, v in res.items() if k[0] == name]
        with open(d / f"judge_{name}.jsonl", "w") as f:
            for i, v in rows:
                f.write(json.dumps({"id": i, **v}) + "\n")
        ok = [v["counts"] for _, v in rows if v.get("counts")]
        tot = {k: sum(c[k] for c in ok) for k in ("SUPPORTED", "CONTRADICTED", "UNSUPPORTED", "NOT_ASSESSED")}
        assessed = tot["SUPPORTED"] + tot["CONTRADICTED"] + tot["UNSUPPORTED"]
        per = [(c["CONTRADICTED"] + c["UNSUPPORTED"]) / max(1, c["SUPPORTED"] + c["CONTRADICTED"] + c["UNSUPPORTED"]) for c in ok]
        summary[name] = {"parsed": len(ok), "of": len(rows), "claims": tot,
                         "assertion_risk_pooled": round((tot["CONTRADICTED"] + tot["UNSUPPORTED"]) / max(1, assessed), 4),
                         "assertion_risk_mean_per_doc": round(sum(per) / max(1, len(per)), 4),
                         "claims_per_explanation": round(sum(sum(c.values()) for c in ok) / max(1, len(ok)), 2)}
    json.dump(summary, open(d / "judge_summary.json", "w"), indent=1)
    log(json.dumps(summary))


if __name__ == "__main__":
    main()
