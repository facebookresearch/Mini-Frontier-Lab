import json, time, urllib.request, random

ENDPOINTS = {
    "ds": ("http://127.0.0.1:8002/v1/chat/completions", "deepseek-v4-flash"),
    "qwen": ("http://127.0.0.1:8001/v1/chat/completions", "qwen38-27b"),
}

def chat(messages, which="ds", max_tokens=16000, temperature=0.8, thinking=True, timeout=3000, retries=2):
    url, model = ENDPOINTS[which]
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "top_p": 0.95}
    if which == "ds":
        body["chat_template_kwargs"] = {"thinking": thinking}
    elif not thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    data = json.dumps(body).encode()
    last = None
    for i in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read())
            m = d["choices"][0]["message"]
            return m.get("content") or "", (m.get("reasoning_content") or m.get("reasoning") or ""), d.get("usage", {}), d["choices"][0].get("finish_reason")
        except Exception as e:
            last = e
            time.sleep(3 + random.random() * 5)
    raise last
