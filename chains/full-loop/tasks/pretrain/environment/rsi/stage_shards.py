#!/usr/bin/env python3
"""Download the pinned training shards (16 parallel streams), verify size and sha256, rename into place."""
import argparse, hashlib, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser(); ap.add_argument("--pin", required=True); ap.add_argument("--dest", required=True)
ap.add_argument("--workers", type=int, default=16); a = ap.parse_args()
pin = json.load(open(a.pin)); t0 = time.time()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def get(name):
    want, path = pin["files"][name], os.path.join(a.dest, name)
    for attempt in range(5):
        if os.path.exists(path) and os.path.getsize(path) == want["size"] and sha(path) == want["sha256"]:
            return name
        url = f"https://huggingface.co/datasets/{pin['repo']}/resolve/{pin['revision']}/{name}"
        subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", path + ".partial", url], check=False)
        if os.path.exists(path + ".partial"):
            os.replace(path + ".partial", path)
        time.sleep(attempt)
    raise RuntimeError(f"could not stage {name}")


with ThreadPoolExecutor(a.workers) as ex:
    done = list(ex.map(get, sorted(pin["files"])))
print(json.dumps({"shards": len(done), "seconds": round(time.time() - t0), "dest": a.dest}))
