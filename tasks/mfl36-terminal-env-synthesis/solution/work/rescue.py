"""Rescue pass: more repair rounds for tasks that ended invalid in the main pipeline."""
import asyncio, json, os, sys
from pathlib import Path
sys.path.insert(0, '/root/work')
os.environ.setdefault("PLOG", "/root/work/rescue_log.jsonl")
import pipeline3 as P

async def main():
    names = {}
    for l in open("/root/work/pipeline_log.jsonl"):
        r = json.loads(l)
        names[r["name"]] = r
    done = set()
    if P.LOG.exists():
        done = {json.loads(l)["name"] for l in open(P.LOG)}
    todo = [r for n, r in names.items() if r["final"].startswith("invalid") and r["final"] not in ("invalid:infra", "invalid:crash")
            and n not in done and (P.CAND / n).exists()]
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else len(todo)
    todo = todo[:lim]
    print("rescue", len(todo), flush=True)
    lsem = P.PrioSem(int(os.environ.get("LCONC", "150")))
    vsem = asyncio.Semaphore(int(os.environ.get("VCONC", "48")))
    P.load_vcache()
    async def one(r):
        idx = int(r["name"][1:5])
        # suffix the validation dirs so they don't collide with main-pipeline dirs
        orig = P.VAL
        return await P.process(r["idea"], idx, lsem, vsem, max_repairs=2)
    res = await asyncio.gather(*[one(r) for r in todo])
    from collections import Counter
    print(Counter(x.get("final") for x in res))

asyncio.run(main())
