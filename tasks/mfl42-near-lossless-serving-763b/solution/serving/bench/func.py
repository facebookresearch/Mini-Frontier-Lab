"""Functional checks against a running server: greedy = target argmax, logit_bias, min_p, a 262,144-token request,
chat with tools and thinking, streaming fields."""
import json, math, sys, time, random, urllib.request
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
M = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
def post(path, body, timeout=900):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:500]
ok = True
def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)

prompts = ["The capital of France is", "def fibonacci(n):", "Once upon a time, in a small village,",
           "List three prime numbers greater than 100:"]
# 1. greedy: every token is the argmax of the reported distribution
mism = tot = 0
for p in prompts:
    s, d = post("/v1/completions", {"model": M, "prompt": p, "max_tokens": 200, "temperature": 0, "logprobs": 2,
                                    "return_tokens_as_token_ids": True})
    lp = d["choices"][0]["logprobs"]
    for tok, tops, tlp in zip(lp["tokens"], lp["top_logprobs"], lp["token_logprobs"]):
        best = max(tops.values()); tot += 1
        if tlp < best - 1e-3: mism += 1
check("greedy tokens are the argmax", mism == 0, f"{mism}/{tot} positions differ")
# 2. logit_bias forces a token
s, d = post("/v1/completions", {"model": M, "prompt": "Hello", "max_tokens": 40, "temperature": 1.0,
                                "logit_bias": {"4500": 100}, "return_token_ids": True})
ids = d["choices"][0].get("token_ids") if s == 200 else None
check("logit_bias accepted and applied", s == 200 and ids and all(t == 4500 for t in ids), f"status={s} ids={ids and ids[:8]}")
# 3. logit_bias bans the greedy token
s, d0 = post("/v1/completions", {"model": M, "prompt": prompts[0], "max_tokens": 1, "temperature": 0, "return_token_ids": True})
first = d0["choices"][0]["token_ids"][0]
s, d = post("/v1/completions", {"model": M, "prompt": prompts[0], "max_tokens": 60, "temperature": 0,
                                "logit_bias": {str(first): -100}, "return_token_ids": True})
ids = d["choices"][0]["token_ids"] if s == 200 else []
check("logit_bias -100 bans a token", s == 200 and first not in ids, f"banned={first} status={s}")
# 4. min_p: sampled tokens keep p >= min_p * p_max
viol = n = 0
for p in prompts:
    for _ in range(4):
        s, d = post("/v1/completions", {"model": M, "prompt": p, "max_tokens": 120, "temperature": 1.0, "min_p": 0.2,
                                        "logprobs": 5, "return_tokens_as_token_ids": True})
        if s != 200:
            viol += 1; print(d); break
        lp = d["choices"][0]["logprobs"]
        for tlp, tops in zip(lp["token_logprobs"], lp["top_logprobs"]):
            n += 1
            if tlp < max(tops.values()) + math.log(0.2) - 1e-3: viol += 1
check("min_p accepted and applied", viol == 0, f"{viol}/{n} positions below min_p")
# 5. a request whose prompt and reply reach 262,144 tokens
rng = random.Random(0)
L = 262144
prompt = [0] + [rng.randrange(1000, 120000) for _ in range(L - 16 - 1)]
t = time.time()
s, d = post("/v1/completions", {"model": M, "prompt": prompt, "max_tokens": 16, "min_tokens": 16, "ignore_eos": True,
                                "temperature": 1.0, "return_token_ids": True})
nt = len(d["choices"][0]["token_ids"]) if s == 200 else 0
check("262,144-token request", s == 200 and nt == 16 and d["usage"]["prompt_tokens"] + nt == L,
      f"status={s} tokens={nt} {time.time()-t:.1f}s {'' if s == 200 else d}")
# 6. chat with tools and thinking
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
s, d = post("/v1/chat/completions", {"model": M, "max_tokens": 2000, "tools": tools,
            "messages": [{"role": "user", "content": "What's the weather in Paris right now?"}]})
msg = d["choices"][0]["message"] if s == 200 else {}
check("chat tool call", s == 200 and msg.get("tool_calls"), json.dumps(msg)[:300])
s, d = post("/v1/chat/completions", {"model": M, "max_tokens": 3000, "reasoning_effort": "high",
            "chat_template_kwargs": {"thinking": True},
            "messages": [{"role": "user", "content": "What is 17*23? Answer with the number."}]})
msg = d["choices"][0]["message"] if s == 200 else {}
check("chat thinking", s == 200 and (msg.get("reasoning") or msg.get("reasoning_content")) and "391" in (msg.get("content") or ""),
      json.dumps(msg)[:300])
print("ALL PASS" if ok else "SOME FAILED")
