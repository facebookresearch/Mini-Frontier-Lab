#!/usr/bin/env python3
"""Download the pinned FineWeb CC-MAIN-2025-18 parquet files and verify each against its LFS sha256.

Usage: python download_parquet.py --tree fineweb_cc18_tree_9bb295d.json --dest DIR [--workers 16] [--only 000_00000,...]
Files are written as NAME.partial and renamed only after the sha256 matches. Re-running skips verified files.
Works the same on a workstation and inside a Daytona sandbox.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = "HuggingFaceFW/fineweb"
REV = "9bb295ddab0e05d785b879661af7260fed5140fc"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def fetch(entry, dest):
    name = os.path.basename(entry["path"])
    out = os.path.join(dest, name)
    want = entry["lfs"]["oid"]
    if os.path.exists(out + ".ok"):
        return name, "cached", 0.0
    t0 = time.time()
    for attempt in range(5):
        part = out + ".partial"
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{entry['path']}"
        # stall timeout: give up on a connection that stalls below 1 KB/s for 120 s, then retry
        subprocess.run(["curl", "-sSfL", "--retry", "5", "--retry-delay", "5", "--connect-timeout", "30", "--speed-limit",
                        "1024", "--speed-time", "120", "-C", "-", "-o", part, url], check=False)
        if os.path.exists(part) and os.path.getsize(part) == entry["size"] and sha256_file(part) == want:
            os.rename(part, out)
            open(out + ".ok", "w").write(want + "\n")
            return name, "ok", time.time() - t0
        if os.path.exists(part) and os.path.getsize(part) >= entry["size"]:
            os.remove(part)  # wrong bytes: start over
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only", default="", help="comma-separated file stems")
    a = ap.parse_args()
    tree = [x for x in json.load(open(a.tree)) if x.get("type") == "file" and x["path"].endswith(".parquet")]
    tree.sort(key=lambda x: x["path"])
    if a.only:
        keep = set(a.only.split(","))
        tree = [x for x in tree if os.path.basename(x["path"])[:-8] in keep]
    os.makedirs(a.dest, exist_ok=True)
    total = sum(x["size"] for x in tree)
    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch, e, a.dest): e for e in tree}
        for f in as_completed(futs):
            name, status, sec = f.result()
            done += futs[f]["size"]
            el = time.time() - t0
            print(f"{name} {status} {sec:.0f}s | {done/1e9:.1f}/{total/1e9:.1f} GB, {done/1e6/max(el,1):.0f} MB/s avg", flush=True)
    print(json.dumps({"files": len(tree), "bytes": total, "sec": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    sys.exit(main())
