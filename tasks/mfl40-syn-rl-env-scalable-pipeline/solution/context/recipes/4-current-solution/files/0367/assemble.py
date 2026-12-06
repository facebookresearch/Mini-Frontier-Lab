"""Stage final tasks. usage: assemble.py <stage dir> [exclude list file]
Copies eligible pool tasks to <stage dir>/tasks/<name>. Prints count."""
import json, os, re, shutil, sys
from pathlib import Path
POOL = Path("/app/work/pool")
stage = Path(sys.argv[1]); excl = set()
if len(sys.argv) > 2 and os.path.exists(sys.argv[2]):
    excl = {l.strip() for l in open(sys.argv[2]) if l.strip()}
(stage / "tasks").mkdir(parents=True, exist_ok=True)
n = 0; skipped = []
for d in sorted(POOL.iterdir()):
    name = d.name
    if name in excl: skipped.append((name, "excluded")); continue
    need = ["instruction.md", "task.toml", "environment/Dockerfile", "solution/solve.sh", "tests/test.sh", "tests/test_outputs.py"]
    if any(not (d / f).exists() for f in need): skipped.append((name, "missing")); continue
    files = [p for p in d.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    if len(files) > 150 or size > 4_500_000: skipped.append((name, "size")); continue
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,62}", name): skipped.append((name, "name")); continue
    dst = stage / "tasks" / name
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(d, dst)
    for junk in list(dst.rglob("__pycache__")) + list(dst.rglob(".pytest_cache")):
        shutil.rmtree(junk, ignore_errors=True)
    n += 1
print("staged", n, "skipped", skipped[:20], len(skipped))
