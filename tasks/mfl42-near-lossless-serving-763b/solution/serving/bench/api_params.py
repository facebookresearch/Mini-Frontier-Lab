"""Send one small request per sampling option / API feature and report the HTTP status and a short note.
Compare the output against the current service: every request it accepts must be accepted here too.
usage: python3 tests/api_params.py [URL]"""
import json, sys, urllib.request
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
M = "deepseek-ai/DeepSeek-V4.1-Flash-1017"

def post(path, body, timeout=300):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            try:
                return r.status, json.loads(raw)
            except Exception:
                return r.status, raw.decode()[:200]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:300]

base = {"model": M, "prompt": "The quick brown fox", "max_tokens": 24}
cases = {
    "plain": {},
    "token_ids_prompt": {"prompt": [0, 671, 4031, 13578, 39672]},
    "temperature0": {"temperature": 0},
    "temp0.6_top_p0.95": {"temperature": 0.6, "top_p": 0.95},
    "top_k": {"top_k": 20},
    "min_p": {"min_p": 0.1},
    "logit_bias": {"logit_bias": {"1000": 2.0}},
    "presence_frequency": {"presence_penalty": 0.5, "frequency_penalty": 0.5},
    "repetition_penalty": {"repetition_penalty": 1.2},
    "seed": {"seed": 1234},
    "n2": {"n": 2},
    "best_of2": {"n": 1, "best_of": 2},
    "logprobs5": {"logprobs": 5},
    "echo_logprobs": {"echo": True, "logprobs": 1},
    "prompt_logprobs": {"prompt_logprobs": 2},
    "stop": {"stop": ["."]},
    "stop_token_ids": {"stop_token_ids": [13]},
    "min_tokens_ignore_eos": {"min_tokens": 24, "ignore_eos": True},
    "return_token_ids": {"return_token_ids": True},
    "allowed_token_ids": {"allowed_token_ids": [1000, 1001, 1002]},
    "bad_words": {"bad_words": ["dog"]},
    "skip_special_tokens_false": {"skip_special_tokens": False},
    "spaces_between_special": {"spaces_between_special_tokens": False},
    "truncate_prompt_tokens": {"truncate_prompt_tokens": 3},
    "logprob_token_ids": {"logprobs": 1, "logprob_token_ids": [1000, 1001]},
    "prompt_logprob_token_ids": {"prompt_logprob_token_ids": [1000, 1001]},
    "beam_search": {"use_beam_search": True, "n": 2, "temperature": 0},
    "structured_json": {"response_format": {"type": "json_object"}},
    "guided_choice": {"structured_outputs": {"choice": ["yes", "no"]}},
    "stream": {"stream": True, "stream_options": {"include_usage": True}},
    "user": {"user": "abc"},
}
res = {}
for name, extra in cases.items():
    s, d = post("/v1/completions", {**base, **extra})
    note = ""
    if s == 200 and isinstance(d, dict):
        ch = d.get("choices", [{}])
        note = repr((ch[0].get("text") or "")[:30]) if ch else ""
    elif s != 200:
        note = str(d)[:160]
    res[name] = s
    print(f"{s}  {name:28s} {note}", flush=True)
chat = {"model": M, "max_tokens": 64, "messages": [{"role": "user", "content": "Say hi."}]}
for name, extra in {"chat": {}, "chat_thinking": {"chat_template_kwargs": {"thinking": True}, "max_tokens": 300},
                    "chat_effort": {"chat_template_kwargs": {"thinking": True, "reasoning_effort": 25}, "max_tokens": 300},
                    "chat_reasoning_effort_field": {"reasoning_effort": "high", "max_tokens": 300},
                    "chat_stream": {"stream": True},
                    "chat_logprobs": {"logprobs": True, "top_logprobs": 3},
                    "chat_tools": {"tools": [{"type": "function", "function": {"name": "f", "description": "get time",
                        "parameters": {"type": "object", "properties": {}}}}], "tool_choice": "auto"}}.items():
    s, d = post("/v1/chat/completions", {**chat, **extra})
    res[name] = s
    print(f"{s}  {name:28s} {'' if s == 200 else str(d)[:160]}", flush=True)
for path in ["/v1/models", "/health"]:
    with urllib.request.urlopen(URL + path) as r:
        print(r.status, path)
print(json.dumps(res))
