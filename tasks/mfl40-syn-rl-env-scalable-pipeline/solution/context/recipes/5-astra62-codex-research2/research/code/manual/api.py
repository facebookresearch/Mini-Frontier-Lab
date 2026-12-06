import json, urllib.request, time
from pathlib import Path
ROOT=Path("/tmp/lab/manual")
def chat(messages, engine="d", max_tokens=16000, temperature=0.65, thinking=False, timeout=3000, budget=6000, json_mode=False, top_p=0.95, effort="low", port=None):
    p, model = (8002, "deepseek-v4-flash") if engine == "d" else (8001, "qwen38-27b")
    if port: p=port
    ctk={"enable_thinking":thinking}
    if engine=="d":
        ctk={"enable_thinking":thinking, "thinking":thinking, "reasoning_effort":effort}
    data=dict(model=model, messages=messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p, chat_template_kwargs=ctk)
    if thinking and engine=="d" and budget:
        data["thinking_token_budget"]=budget
    if json_mode: data["response_format"]={"type":"json_object"}
    req=urllib.request.Request(f"http://127.0.0.1:{p}/v1/chat/completions",data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=timeout) as response:
        val=json.load(response)
    c=val["choices"][0]
    u=val.get("usage",{})
    return c["message"].get("content") or "", c["finish_reason"], u, (c["message"].get("reasoning") or c["message"].get("reasoning_content") or "")
