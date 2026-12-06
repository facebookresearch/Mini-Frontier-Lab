import asyncio, json, os, sys, time
os.environ["CUTFILE"] = "cutoff_rr.json"
import orch4
from common import *
def last_verdict(slug):
    try: ev = [json.loads(l) for l in open(orch4.CANDS / slug / "events.jsonl") if l.strip()]
    except Exception: return None
    rv = [e.get("verdict") for e in ev if e.get("ev") == "reviewed"]
    return rv[-1] if rv else None
async def one(slug):
    try:
        d = orch4.CANDS / slug
        files = read_task(orch4.POOL / slug)
        old = files["instruction.md"]
        verdict = await orch4.do_review(slug, d, files, tag="rereview")
        if verdict != "none" and files["instruction.md"] != old and (orch4.POOL / slug / "instruction.md").exists():
            (d / "instruction_before_rereview.md").write_text(old)
            (orch4.POOL / slug / "instruction.md").write_text(files["instruction.md"])
        return verdict
    except Exception as e:
        return "exc:" + repr(e)[:80]
async def main():
    todo = [p.name for p in sorted(orch4.POOL.iterdir()) if (p / "instruction.md").exists() and last_verdict(p.name) in (None, "none")]
    print("todo", len(todo), todo, flush=True)
    res = await asyncio.gather(*[one(s) for s in todo])
    import collections
    print("rereview", dict(collections.Counter(res)), flush=True)
    s = await session(); await s.close()
asyncio.run(main())
