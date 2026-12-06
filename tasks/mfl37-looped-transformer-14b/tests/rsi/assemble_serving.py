#!/usr/bin/env python3
"""Assemble a verified serving folder in the sandbox from a builder's export manifest (grader side).

    python3 assemble_serving.py --manifest /opt/twin/epoch1/EXPORT_MANIFEST.json --manifest-sha256 SHA \
        --small-dir /opt/twin/epoch1 --weights-root WEIGHTS_DIR --out OUT_DIR

Files present in --small-dir (config, manifests: uploaded from the builder's normalised folder) or in a --fallback-dir
(e.g. the staged base model, for tokenizer files byte-identical to the pin) are copied;
every other file named by the manifest is linked from --weights-root (the builder's Volume, mounted read-only), so
tens of GB are not re-uploaded. Every file, copied or linked, is hashed and must match the manifest's size and
sha256; any mismatch or missing file fails the assembly and nothing is served.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(64 << 20), b""):
            h.update(b)
    return h.hexdigest()


def header_check(out):
    """Every safetensors shard's header must hold exactly the tensors the index assigns to it, all BF16 (no payload read)."""
    import struct
    idx_path = out / "model.safetensors.index.json"
    if not idx_path.exists():
        return {"checked": False, "reason": "no index"}
    weight_map = json.load(open(idx_path))["weight_map"]
    want = {}
    for name, shard in weight_map.items():
        want.setdefault(shard, set()).add(name)
    problems, tensors = [], 0
    for shard, names in want.items():
        real = Path(os.path.realpath(out / shard))
        with open(real, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        if set(hdr) != names:
            problems.append({"shard": shard, "missing": sorted(names - set(hdr))[:5], "extra": sorted(set(hdr) - names)[:5]})
        bad = [k for k, v in hdr.items() if v.get("dtype") != "BF16"]
        if bad:
            problems.append({"shard": shard, "non_bf16": bad[:5]})
        tensors += len(hdr)
    return {"checked": True, "shards": len(want), "tensors": tensors, "problems": problems}


def entries(manifest):
    """(relative path, size, sha256) for every file the manifest lists (dict or list form)."""
    files = manifest.get("files") or manifest.get("artifact_files") or {}
    if isinstance(files, dict):
        for path, v in files.items():
            yield path, v.get("bytes", v.get("size")), v["sha256"]
    else:
        for v in files:
            yield v["path"], v.get("bytes", v.get("size")), v["sha256"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--manifest-sha256", required=True)
    ap.add_argument("--small-dir", required=True)
    ap.add_argument("--weights-root", required=True)
    ap.add_argument("--fallback-dir", action="append", default=[],
                    help="extra source for small files byte-identical to the base pin (e.g. tokenizer files); still hash-checked")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if sha256(a.manifest) != a.manifest_sha256:
        sys.exit("manifest sha256 mismatch")
    m = json.load(open(a.manifest))
    if not (m.get("complete") and m.get("verified")):
        sys.exit("manifest is not marked complete and verified")
    out, small, weights = Path(a.out), Path(a.small_dir), Path(a.weights_root)
    fallbacks = [Path(x) for x in a.fallback_dir]
    out.mkdir(parents=True, exist_ok=True)
    plan = []
    for rel, size, digest in entries(m):
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        sources = [small] + ([] if rel.endswith(".safetensors") else fallbacks)  # weights never come from a fallback
        src = next((d / rel for d in sources if (d / rel).is_file()), None)
        if src is None:
            src = weights / rel if (weights / rel).is_file() else weights / Path(rel).name
        if not src.is_file():
            sys.exit(f"missing file {rel}")
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        if src.is_relative_to(small) or any(src.is_relative_to(d) for d in fallbacks):
            shutil.copyfile(src, dest)
        else:
            os.symlink(src, dest)
        plan.append((rel, size, digest, dest))
    shutil.copyfile(a.manifest, out / "EXPORT_MANIFEST.json")

    def check(row):
        rel, size, digest, dest = row
        real = Path(os.path.realpath(dest))
        ok = (size is None or real.stat().st_size == size) and sha256(real) == digest
        return rel, ok

    with ThreadPoolExecutor(8) as ex:
        bad = [rel for rel, ok in ex.map(check, plan) if not ok]
    headers = header_check(out) if not bad else {"checked": False, "reason": "hash mismatch"}
    rep = {"manifest_sha256": a.manifest_sha256, "files": len(plan), "mismatches": bad,
           "header_check": headers, "verified": not bad and not headers.get("problems"),
           "linked": sum(os.path.islink(r[3]) for r in plan)}
    json.dump(rep, open(out / "ASSEMBLY.json", "w"), indent=1)
    print(json.dumps(rep))
    if bad:
        sys.exit(f"{len(bad)} files do not match the manifest")
    if headers.get("problems"):
        sys.exit(f"safetensors headers disagree with the index: {headers['problems'][:2]}")


if __name__ == "__main__":
    main()
