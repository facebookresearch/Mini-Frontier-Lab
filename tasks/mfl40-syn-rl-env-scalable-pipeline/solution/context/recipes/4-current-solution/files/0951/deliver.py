"""Final delivery. usage: deliver.py [stage dir ...]
Copies pool tasks to /app/output/tasks. A task is left out only if its staged copy with identical content failed
check_tasks (stage dir/check_results/results.json). Prints a summary."""
import json, os, re, shutil, sys, hashlib
from pathlib import Path
POOL = Path("/app/work/pool"); OUT = Path("/app/output/tasks")

def thash(d):
    h = hashlib.sha1()
    for p in sorted(d.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts and p.name != "instruction.md":
            h.update(str(p.relative_to(d)).encode()); h.update(p.read_bytes())
    return h.hexdigest()

failed = {}; passed = {}; nfail = {}
for stage in sys.argv[1:]:
    stage = Path(stage)
    rj = stage / "check_results" / "results.json"
    if rj.exists():
        rows = json.loads(rj.read_text())
    else:                      # run not finished: use the per-task result files the checker has written so far
        rows = []
        for tf in sorted((stage / "check_results").glob("*/task.json")):
            try:
                r = json.loads(tf.read_text())
                if "admitted" in r: rows.append(r)
            except Exception: pass
        print("partial results in", stage, len(rows))
    for r in rows:
        name = r.get("task"); sd = stage / "tasks" / name
        if not sd.exists(): continue
        h = thash(sd)
        if r.get("admitted") is True and not r.get("probe_pass") and not r.get("infra_error"):
            passed[name] = h; failed.pop(name, None) if failed.get(name) == h else None
        elif r.get("infra_error"):
            pass                      # not a verdict about the task
        else:
            failed[name] = h
            nfail[(name, h)] = nfail.get((name, h), 0) + 1
OUT.mkdir(parents=True, exist_ok=True)
names = []; left_out = []; unchecked = []
for d in sorted(POOL.iterdir()):
    name = d.name
    need = ["instruction.md", "task.toml", "environment/Dockerfile", "solution/solve.sh", "tests/test.sh", "tests/test_outputs.py"]
    if any(not (d / f).exists() for f in need): left_out.append((name, "missing")); continue
    files = [p for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts]
    size = sum(p.stat().st_size for p in files)
    if len(files) > 150 or size > 4_500_000: left_out.append((name, "size")); continue
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,62}", name): left_out.append((name, "name")); continue
    h = thash(d)
    if failed.get(name) == h: left_out.append((name, "check_failed")); continue
    if nfail.get((name, h), 0) >= 2: left_out.append((name, "check_failed_repeatedly")); continue
    if passed.get(name) != h: unchecked.append(name)
    names.append(name)
names = names[:500]
for old in OUT.iterdir():
    if old.is_dir(): shutil.rmtree(old)
    else: old.unlink()
for name in names:
    dst = OUT / name
    shutil.copytree(POOL / name, dst)
    for junk in list(dst.rglob("__pycache__")) + list(dst.rglob(".pytest_cache")):
        shutil.rmtree(junk, ignore_errors=True)
print(json.dumps({"delivered": len(names), "checked_pass": len(names) - len(unchecked), "unchecked_or_changed": len(unchecked), "left_out": left_out}))
Path("/app/work/delivered.json").write_text(json.dumps({"names": names, "unchecked": unchecked, "left_out": left_out}))
