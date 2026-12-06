"""Quality-judge proxy over pool tasks. usage: judge.py [qw|ds] [conc]
Writes /app/work/judge/<slug>.json = {hash, verdict{...}}. Re-runnable (skips tasks whose instruction hash is unchanged)."""
import asyncio, json, sys, hashlib, re, os
from common import *
import prompts
POOL = WORK / "pool"; JD = WORK / "judge"; JD.mkdir(exist_ok=True)
which = sys.argv[1] if len(sys.argv) > 1 else "qw"
conc = int(sys.argv[2]) if len(sys.argv) > 2 else 32

def pkg_of(d):
    files = {}
    for p in sorted(d.rglob("*")):
        if p.is_file() and p.name not in ("task.toml", "test.sh") and p.stat().st_size < 60000:
            try: files[str(p.relative_to(d))] = p.read_text()
            except Exception: pass
    order = ["instruction.md", "environment/Dockerfile"] + sorted(k for k in files if k.startswith("environment/") and k != "environment/Dockerfile") + sorted(k for k in files if k.startswith("solution/")) + sorted(k for k in files if k.startswith("tests/"))
    txt = render_files(files, [k for k in order if k in files])
    return txt[:150000]

def parse_json(t):
    m = re.search(r"\{.*\}", t or "", re.S)
    if not m: return None
    try: return json.loads(m.group(0))
    except Exception:
        try: return json.loads(re.sub(r",\s*([}\]])", r"\1", m.group(0)))
        except Exception: return None

async def one(d, semx):
    slug = d.name
    h = hashlib.sha1((d / "instruction.md").read_bytes() + (d / "tests/test_outputs.py").read_bytes()).hexdigest()
    out = JD / f"{slug}.json"
    if out.exists():
        try:
            if json.loads(out.read_text()).get("hash") == h: return
        except Exception: pass
    prompt = prompts.JUDGE.format(files=pkg_of(d))
    async with semx:
        if out.exists():
            try:
                if json.loads(out.read_text()).get("hash") == h: return
            except Exception: pass
        for attempt in range(2):
            if which == "qw":
                content, fin, usage = await chat([{"role": "user", "content": prompt}], max_tokens=12000, temperature=0.2, model=QW, tag="judge", extra={"chat_template_kwargs": {"reasoning_effort": "medium"}})
            else:
                content, fin, usage = await chat([{"role": "user", "content": prompt}], max_tokens=12000, temperature=0.2, effort=os.environ.get("JUDGE_EFFORT","low"), tag="judge_ds")
            v = parse_json(content)
            if isinstance(v, dict) and "C1" in v:
                out.write_text(json.dumps({"hash": h, "verdict": v, "by": which}))
                return
    out.write_text(json.dumps({"hash": h, "verdict": None, "by": which}))

async def main():
    semx = asyncio.Semaphore(conc)
    ds = [d for d in sorted(POOL.iterdir()) if (d / "instruction.md").exists() and (d / "tests/test_outputs.py").exists()]
    if os.environ.get("REV") == "1": ds = ds[::-1]
    await asyncio.gather(*[one(d, semx) for d in ds])
    s = await session(); await s.close()
    tot = 0; allok = 0; cnt = {}
    for f in JD.glob("*.json"):
        v = json.loads(f.read_text()).get("verdict")
        if not v: continue
        tot += 1
        bad = [k for k in ("C1","C2","C3","C4","C5","C6","C7") if v.get(k) is False]
        if not bad: allok += 1
        for k in bad: cnt[k] = cnt.get(k, 0) + 1
    print("judged", tot, "all-ok", allok, "fails", cnt)
asyncio.run(main())
