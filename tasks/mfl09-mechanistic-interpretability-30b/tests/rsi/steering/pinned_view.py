"""Build a fresh model directory that exposes exactly the pinned file set (next-round grader fix): one symlink per pinned
file, nothing else. Extra files an agent may have left beside the staged model (code, configs, tokenizer overrides) are
never visible to the loaders. Content is still verified afterwards (stage_model.py hashes every exposed file).

    python3 pinned_view.py --pin MODEL_PIN.json --src /model-cache/muse --dst /root/muse

Exit 0 = view built; 1 = a pinned file is missing from --src (or --dst already exists and is not empty).
"""
import argparse
import json
import os
import sys
from pathlib import Path


def build(pin, src, dst):
    files = json.load(open(pin))["files"]
    src, dst = Path(src), Path(dst)
    if dst.is_symlink() or (dst.exists() and any(dst.iterdir())):
        return 1, f"{dst} exists and is not an empty directory"
    missing = [f["path"] for f in files if not (src / f["path"]).is_file()]
    if missing:
        return 1, f"pinned files missing from {src}: {missing[:5]}"
    dst.mkdir(parents=True, exist_ok=True)
    for f in files:
        link = dst / f["path"]
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(src / f["path"], link)
    return 0, f"{len(files)} pinned files exposed in {dst}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    rc, msg = build(a.pin, a.src, a.dst)
    print(json.dumps({"rc": rc, "message": msg}))
    sys.exit(rc)


if __name__ == "__main__":
    main()
