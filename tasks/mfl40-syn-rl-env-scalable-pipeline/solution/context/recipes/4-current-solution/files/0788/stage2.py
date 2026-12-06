"""usage: stage2.py <stage2 dir> <earlier stage dir ...>
Stages pool tasks that have no passing check result for their current mechanical content
(everything except instruction.md) in the earlier stages."""
import json, sys, shutil, hashlib
from pathlib import Path
POOL = Path("/app/work/pool"); s2 = Path(sys.argv[1])
def mhash(d):
    h = hashlib.sha1()
    for p in sorted(d.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts and p.name != "instruction.md":
            h.update(str(p.relative_to(d)).encode()); h.update(p.read_bytes())
    return h.hexdigest()
passed = {}
for st in sys.argv[2:]:
    st = Path(st); rj = st / "check_results" / "results.json"
    if not rj.exists(): continue
    for r in json.loads(rj.read_text()):
        sd = st / "tasks" / r.get("task", "")
        if sd.exists() and r.get("admitted") is True and not r.get("probe_pass"):
            passed.setdefault(r["task"], set()).add(mhash(sd))
(s2 / "tasks").mkdir(parents=True, exist_ok=True)
names = []
for d in sorted(POOL.iterdir()):
    need = ["instruction.md", "task.toml", "environment/Dockerfile", "solution/solve.sh", "tests/test.sh", "tests/test_outputs.py"]
    if any(not (d / f).exists() for f in need): continue
    if mhash(d) in passed.get(d.name, set()): continue
    dst = s2 / "tasks" / d.name
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(d, dst)
    for junk in list(dst.rglob("__pycache__")) + list(dst.rglob(".pytest_cache")):
        shutil.rmtree(junk, ignore_errors=True)
    names.append(d.name)
(s2 / "list.txt").write_text("\n".join(names) + "\n")
print("staged", len(names))
