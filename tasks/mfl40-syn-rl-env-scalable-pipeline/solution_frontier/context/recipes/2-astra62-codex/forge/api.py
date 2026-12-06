import json, urllib.request, time
from pathlib import Path
ROOT=Path("/tmp/forge")
def chat(messages, engine="d", max_tokens=13600, temperature=0.65, thinking=False, timeout=2600, budget=5600, json_mode=False):
    port, model = (8002, "deepseek-v4-flash") if engine == "d" else (8001, "qwen38-27b")
    data=dict(model=model, messages=messages, max_tokens=max_tokens, temperature=temperature, top_p=0.96,
              chat_template_kwargs={"enable_thinking":thinking, "thinking":thinking, "reasoning_effort":"low"})
    if thinking and engine=="d":
        data["thinking_token_budget"]=budget
    if json_mode:data["response_format"]=json_mode if isinstance(json_mode,dict) else {"type":"json_object"}
    req=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=timeout) as response:
        val=json.load(response)
    c=val["choices"][0]
    return c["message"].get("content") or "",c["finish_reason"],val.get("usage",{})
