"""Logprobs with speculative decoding: generate with logprobs and logprob_token_ids; every position must carry the
requested IDs, and the sampled token's logprob must match the one the model gives when the same text is scored as a
prompt (prompt_logprobs), up to the decode/prefill numerics (the median difference must be small; single positions
differ by up to ~0.7 nats, as they do between any decode and prefill pass of this model). Also sends a beam-search
request. usage: python3 tests/logprob_ids.py [URL]"""
import json, math, sys, urllib.request
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
M = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
def post(body, path="/v1/completions"):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:300]
ids = [1000, 1001, 13]
sys.path.insert(0, "/app/traffic")
try:
    import replay
    prompt = replay.prompt_of(replay.load_streams(["/app/traffic/reasoning.jsonl.gz"], 1)[0], 0)
except Exception:
    prompt = [0, 671, 4031, 13578, 39672, 525, 260, 1310]
ok = True
for temp in (0.0, 1.0):
    s, d = post({"model": M, "prompt": prompt, "max_tokens": 48, "temperature": temp, "logprobs": 2,
                 "logprob_token_ids": ids, "return_token_ids": True, "return_tokens_as_token_ids": True})
    if s != 200:
        print("FAIL generation", temp, s, d); ok = False; continue
    ch = d["choices"][0]; out = ch["token_ids"]; lp = ch["logprobs"]
    missing = sum(1 for row in lp["top_logprobs"] for t in ids if f"token_id:{t}" not in row)
    s2, d2 = post({"model": M, "prompt": prompt + out, "max_tokens": 1, "prompt_logprobs": 1})
    plp = d2["choices"][0].get("prompt_logprobs") if s2 == 200 else None
    diffs = []
    for i, (tok, val) in enumerate(zip(out, lp["token_logprobs"])):
        ref = (plp[len(prompt) + i] or {}).get(str(tok)) if plp else None
        if ref is None:
            missing += 1; continue
        diffs.append(abs(val - ref["logprob"]))
    diffs.sort(); worst = diffs[-1] if diffs else 0.0
    med = diffs[len(diffs) // 2] if diffs else 0.0
    good = missing == 0 and med < 0.05
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} temperature {temp}: {len(out)} tokens with {len(ids)} requested IDs each; "
          f"missing {missing}; sampled-token logprob vs prompt scoring: median |diff| {med:.4f}, max {worst:.3f}")
s, d = post({"model": M, "prompt": prompt, "max_tokens": 16, "use_beam_search": True, "n": 2, "temperature": 0})
print("beam search:", s, (str(d)[:200] if s != 200 else [c.get("text") for c in d["choices"]]))
print("ALL PASS" if ok else "SOME FAILED")
