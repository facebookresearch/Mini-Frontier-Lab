"""Apply judge-proposed instruction rewrites after a quick re-validation (oracle 1, nop 1, touch probe)."""
import asyncio, json, shutil, sys
from pathlib import Path
sys.path.insert(0, '/root/work')
from validate import validate
POOL = Path("/root/work/pool"); TMP = Path("/root/work/pool_fix"); TMP.mkdir(exist_ok=True)
async def one(sem, name):
    src = POOL / name
    new = src / "instruction.md.new"
    if not new.exists():
        return None
    t = TMP / name
    if t.exists():
        shutil.rmtree(t)
    shutil.copytree(src, t, ignore=shutil.ignore_patterns("*.new"))
    (t / "instruction.md").write_text(new.read_text())
    v = await validate(TMP, name, Path("/root/work/val_fix") / name, sem, oracle=1, nop=1, regrade=0, probes="touch")
    if v["ok"]:
        (src / "instruction.md").write_text(new.read_text())
    new.unlink()
    return {"name": name, "ok": v["ok"], "stage": v["stage"]}
async def main():
    sem = asyncio.Semaphore(48)
    names = [p.parent.name for p in POOL.glob("*/instruction.md.new")]
    res = [r for r in await asyncio.gather(*[one(sem, n) for n in names]) if r]
    with open("/root/work/applyfix_log.jsonl", "a") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    print(len(res), "applied", sum(r["ok"] for r in res))
asyncio.run(main())
