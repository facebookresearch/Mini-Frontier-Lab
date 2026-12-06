import re, sys, json, concurrent.futures as cf
from pathlib import Path
sys.path.insert(0, "/app/gen")
from llm import chat
PAT = re.compile(r"/tests\b|test_outputs|tests/reference|reference\.py|/solution\b|solve\.sh")
PROMPT = """Below is the instruction file of a task given to an AI agent working in a Linux container. The agent can NOT see any test files, reference implementations, or a /tests or /solution directory (they do not exist while it works). Rewrite the instruction so that it no longer mentions or relies on the tests directory, test file names, the reference implementation, the solution, or how to run the hidden tests. You may keep general statements such as "your program will also be run on other inputs of the same format". Do not change anything else: keep every requirement, path, format, rule and example exactly as it is. Output only the full rewritten instruction.md content, nothing else.

<instruction.md>
{text}
</instruction.md>"""
import hashlib
CACHE = Path("/app/gen/instr_cache"); CACHE.mkdir(exist_ok=True)
def fix(p: Path):
    t = p.read_text()
    if not PAT.search(t):
        return None
    key = CACHE / (hashlib.sha256(t.encode()).hexdigest() + ".md")
    if key.exists():
        p.write_text(key.read_text())
        return f"cached {p.parent.name}"
    out, _, _, fin = chat([{"role": "user", "content": PROMPT.format(text=t)}], which="qwen", max_tokens=16000, temperature=0.2, thinking=False)
    out = out.strip()
    out = re.sub(r"^<instruction.md>\s*|\s*</instruction.md>$", "", out).strip()
    if out.startswith("```"):
        out = re.sub(r"^```[a-z]*\n|\n```$", "", out).strip()
    if fin != "stop" or len(out) < 0.6 * len(t):
        return f"skip {p.parent.name} fin={fin} len={len(out)}/{len(t)}"
    p.write_text(out + "\n")
    key.write_text(out + "\n")
    return f"fixed {p.parent.name} remaining={bool(PAT.search(out))}"
NOTE = "\n\nNote: the working directory is `/app`. Any file or directory named in this task without an absolute path refers to a location inside the `/app` directory; read inputs from there and create the requested files there.\n"
def add_note(p: Path):
    t = p.read_text()
    if "/app/" in t or "`/app`" in t:
        return None
    if re.search(r"(?<![\w.])/(home|etc|opt|data|workspace|usr|var|srv|root|output|mnt|repo|project|code|src|work|logs|input|backup|archive|legacy|archived)\b", t):
        return None
    df = (p.parent / "environment/Dockerfile").read_text()
    wds = re.findall(r"(?im)^\s*WORKDIR\s+(\S+)", df)
    if not wds or wds[-1].rstrip("/") != "/app":
        return f"nonote {p.parent.name} workdir={wds[-1:]}"
    p.write_text(t.rstrip("\n") + NOTE)
    return f"note {p.parent.name}"
if __name__ == "__main__":
    root = Path(sys.argv[1])
    for f in sorted(root.glob("*/instruction.md")):
        r = add_note(f)
        if r: print(r, flush=True)
    files = sorted(root.glob("*/instruction.md"))
    with cf.ThreadPoolExecutor(32) as ex:
        for r in ex.map(fix, files):
            if r: print(r, flush=True)
