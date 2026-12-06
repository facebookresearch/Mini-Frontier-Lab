"""Parallel second repair chain for tasks whose latest version failed validation (the main orchestrator keeps
running its own chain; whichever chain validates first puts the task into the pool).
usage: boost.py   (loops until the repair cutoff or /app/work/boost_stop exists)"""
import asyncio, json, os, sys, time, shutil, glob
os.environ.setdefault("CAPFILE", "cap_b.txt")
import orch4
from orch4 import *

def kmin():
    try: return int(open(WORK / "boost_kmin.txt").read().strip())
    except Exception: return 2

ACTIVE = set()

async def boost(slug, k):
    d = CANDS / slug
    meta = {"category": "software-engineering", "tags": [w for w in slug.split("-")][:5]}
    try:
        files = read_task(d / f"v{k}" / "tasks" / slug)
        report = (d / f"v{k}" / "report.txt").read_text()
        for j in range(2):
            if (POOL / slug).exists() or time.time() > cutoff("repair"): return
            pkg = render_pkg(files)
            nf, usage = await gen_files(prompts.fmt(prompts.REPAIR, files=pkg, report=report[:14000]), "repairB", "low", base_files=files, prio=3 - 0.3 * k)
            if nf is None: return
            files = nf
            vdir = d / f"b{k}_{j}"
            if vdir.exists(): shutil.rmtree(vdir)
            write_task(vdir / "tasks" / slug, files, meta)
            if (POOL / slug).exists(): return
            ok, report = await validate(slug, vdir)
            log(slug, ev="boost_validated", ok=ok, k=k, j=j)
            if ok:
                if (POOL / slug).exists(): return
                verdict = await do_review(slug, d, files, tag="reviewB")
                if (POOL / slug).exists(): return
                write_task(POOL / slug, files, meta)
                (d / "boost.json").write_text(json.dumps({"ok": True, "k": k, "j": j, "verdict": verdict}))
                log(slug, ev="boost_ok", k=k, j=j)
                return
            (vdir / "report.txt").write_text(report)
    except Exception as e:
        log(slug, ev="boost_exc", err=repr(e)[:200])
    finally:
        ACTIVE.discard(slug)

async def main():
    loop = asyncio.get_event_loop()
    loop.create_task(orch4.GATE.ticker()); loop.create_task(orch4.GATE_QW.ticker())
    tasks = []
    while not (WORK / "boost_stop").exists() and time.time() < cutoff("repair"):
        km = kmin(); n = 0
        for d in sorted(CANDS.iterdir()):
            slug = d.name
            if slug in ACTIVE or (POOL / slug).exists(): continue
            vs = sorted(int(p.name[1:]) for p in d.glob("v[0-9]*") if p.name[1:].isdigit())
            if not vs: continue
            k = vs[-1]
            if k < km or not (d / f"v{k}" / "report.txt").exists(): continue
            cl = d / f"boost_{k}.claim"
            if cl.exists(): continue
            cl.write_text(str(time.time()))
            ACTIVE.add(slug); n += 1
            tasks.append(loop.create_task(boost(slug, k)))
        if n: print(time.strftime("%H:%M:%S"), "boost started", n, "kmin", km, "active", len(ACTIVE), flush=True)
        await asyncio.sleep(45)
    print("boost: waiting for", len(ACTIVE), flush=True)
    await asyncio.gather(*tasks, return_exceptions=True)
    s = await session(); await s.close()
    print("boost done", flush=True)

if __name__ == "__main__":
    asyncio.run(main())
