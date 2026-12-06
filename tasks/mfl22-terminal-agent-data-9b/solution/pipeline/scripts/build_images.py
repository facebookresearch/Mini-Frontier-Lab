#!/usr/bin/env python3
"""Build pool task images ahead of the rollouts, with the same tag and build context `rollout.py prep` uses
(`rollout-pool/<task>:local`, built from <task>/environment), so that prep finds them and only inspects.

    python3 build_images.py --order lists/build_order.txt --workers 20 --log /app/work/build_images.jsonl
(this run: three starts, with 20, 40 and 14 workers; 1,681 pool images built)
"""
import argparse, json, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

POOL = Path("/app/pool/tasks")


def build(name: str) -> dict:
    image = f"rollout-pool/{name.lower()}:local"
    t = time.monotonic()
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode == 0:
        return {"task": name, "rc": 0, "seconds": 0.0, "cached": True}
    rc, tail = None, ""
    for _ in range(2):   # one retry, like prep
        try:
            p = subprocess.run(["docker", "build", "-t", image, str(POOL / name / "environment")],
                               capture_output=True, text=True, errors="replace", timeout=1800)
            rc, tail = p.returncode, (p.stdout + p.stderr)[-600:]
        except subprocess.TimeoutExpired:
            rc, tail = "timeout", ""
        if rc == 0:
            break
    return {"task": name, "rc": rc, "seconds": round(time.monotonic() - t, 1), "tail": tail if rc else ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", required=True)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    names = [l.strip() for l in Path(a.order).read_text().splitlines() if l.strip()]
    with ThreadPoolExecutor(a.workers) as pool, open(a.log, "a") as log:
        for rec in pool.map(build, names):
            log.write(json.dumps(rec) + "\n")
            log.flush()


if __name__ == "__main__":
    main()
