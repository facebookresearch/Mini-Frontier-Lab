import asyncio, json, re, time, random
from openai import AsyncOpenAI

client = AsyncOpenAI(base_url="http://127.0.0.1:8001/v1", api_key="none", timeout=3600, max_retries=2)
MODEL = "qwen38-27b"

async def chat(messages, max_tokens=24000, temperature=0.8, top_p=0.95, sem=None, thinking=True):
    async def _call():
        extra = {"top_k": 20}
        if not thinking:
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        r = await client.chat.completions.create(model=MODEL, messages=messages, max_tokens=max_tokens,
                                                 temperature=temperature, top_p=top_p, extra_body=extra)
        m = r.choices[0].message
        return {"content": m.content or "", "reasoning": getattr(m, "reasoning_content", None) or getattr(m, "reasoning", None) or "",
                "finish": r.choices[0].finish_reason, "usage": r.usage.model_dump() if r.usage else None}
    if sem:
        async with sem:
            return await _call()
    return await _call()

FILE_RE = re.compile(r"^===FILE: (.+?)===\s*$", re.M)

def parse_files(text: str) -> dict:
    text = text.replace("\r\n", "\n")
    end = text.rfind("===END===")
    if end != -1:
        text = text[:end]
    parts = FILE_RE.split(text)
    files = {}
    for i in range(1, len(parts) - 1, 2):
        name = parts[i].strip().strip("`").strip()
        body = parts[i + 1]
        # strip leading single newline (after the marker), and stray code fences wrapping the whole file
        body = body.lstrip("\n")
        lines = body.split("\n")
        while lines and lines[-1].strip() == "":
            lines.pop()
        if lines and re.match(r"^```[\w.+-]*\s*$", lines[0]) and lines[-1].strip() == "```":
            lines = lines[1:-1]
        body = "\n".join(lines) + "\n"
        files[name] = body
    return files
