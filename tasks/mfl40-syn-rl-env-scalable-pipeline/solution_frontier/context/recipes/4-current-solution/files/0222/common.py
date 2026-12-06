import asyncio, aiohttp, json, os, re, time, random, hashlib, subprocess, sys
from pathlib import Path

DS = ("http://127.0.0.1:8002/v1", "deepseek-v4-flash")
QW = ("http://127.0.0.1:8001/v1", "qwen38-27b")
WORK = Path("/app/work")
LOG = WORK / "llm_log.jsonl"
_sess = None
_sem = {}

def sem(name, n):
    if name not in _sem:
        _sem[name] = asyncio.Semaphore(n)
    return _sem[name]

async def session():
    global _sess
    if _sess is None:
        _sess = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3000), connector=aiohttp.TCPConnector(limit=0))
    return _sess

async def chat(messages, max_tokens=8000, effort=None, temperature=0.7, model=DS, tag="", conc=200, extra=None):
    """returns (content, finish_reason, usage)"""
    s = await session()
    body = {"model": model[1], "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "top_p": 0.95}
    if effort is not None:
        body["reasoning_effort"] = effort
    if extra:
        body.update(extra)
    for attempt in range(4):
        try:
            async with sem(model[1], conc):
                t = time.time()
                async with s.post(model[0] + "/chat/completions", json=body) as r:
                    j = await r.json()
            if "choices" not in j:
                msg = json.dumps(j)[:500]
                m = re.search(r"maximum context length is (\d+) tokens.*?(\d+) (?:input|prompt) tokens", msg)
                if "context length" in msg or "max_tokens" in msg:
                    body["max_tokens"] = int(body["max_tokens"] * 0.7)
                    if body["max_tokens"] < 2000:
                        return None, "context", {}
                    continue
                await asyncio.sleep(2)
                continue
            ch = j["choices"][0]
            content = ch["message"].get("content") or ""
            usage = j.get("usage", {})
            with open(LOG, "a") as f:
                f.write(json.dumps({"tag": tag, "secs": round(time.time() - t, 1), "usage": usage, "finish": ch.get("finish_reason"), "effort": effort}) + "\n")
            return content, ch.get("finish_reason"), usage
        except Exception as e:
            err = repr(e)
            await asyncio.sleep(2 + attempt * 3)
    return None, "error", {}

FILE_RE = re.compile(r"<<<FILE ([^>\n]+?)>>>\n(.*?)\n?<<<END>>>", re.S)

def parse_files(text):
    files = {}
    for m in FILE_RE.finditer(text or ""):
        p = m.group(1).strip().lstrip("./")
        if ".." in p or p.startswith("/"):
            continue
        body = m.group(2)
        # strip accidental markdown fences wrapping the whole body
        b = body.strip("\n")
        if b.startswith("```") and b.rstrip().endswith("```"):
            b = "\n".join(b.split("\n")[1:-1])
        files[p] = b + "\n"
    return files

def render_files(files, order=None):
    out = []
    keys = order or sorted(files)
    for k in keys:
        out.append(f"<<<FILE {k}>>>\n{files[k].rstrip(chr(10))}\n<<<END>>>")
    return "\n".join(out)

TEST_SH = """#!/bin/bash
# Runs the hidden pytest suite and writes the binary reward.
mkdir -p /logs/verifier
export PYTHONDONTWRITEBYTECODE=1
cd /tests || exit 1
python3 -m pytest -p no:cacheprovider -q -rA /tests/test_outputs.py
rc=$?
if [ $rc -eq 0 ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
exit 0
"""

TASK_TOML = """version = "1.0"

[metadata]
author_name = "synthetic"
difficulty = "hard"
category = "{category}"
tags = [{tags}]

[verifier]
timeout_sec = 900.0

[agent]
timeout_sec = 3600.0

[environment]
build_timeout_sec = 900.0
cpus = 2
memory_mb = 4096
storage_mb = 10240
"""

def write_task(root: Path, files: dict, meta: dict):
    """write a harbor task folder from files dict (paths relative to task root)"""
    import shutil
    if root.exists():
        shutil.rmtree(root)
    for p, c in files.items():
        fp = root / p
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(c)
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "tests/test.sh").write_text(TEST_SH)
    os.chmod(root / "tests/test.sh", 0o755)
    if (root / "solution/solve.sh").exists():
        os.chmod(root / "solution/solve.sh", 0o755)
    tags = ", ".join(json.dumps(t) for t in meta.get("tags", [])[:6])
    (root / "task.toml").write_text(TASK_TOML.format(category=meta.get("category", "software-engineering"), tags=tags))

def read_task(root: Path):
    files = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(root))
            if rel in ("task.toml", "tests/test.sh"):
                continue
            try:
                files[rel] = p.read_text()
            except Exception:
                pass
    return files
