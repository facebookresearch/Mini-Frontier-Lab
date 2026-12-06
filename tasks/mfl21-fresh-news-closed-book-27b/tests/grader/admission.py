#!/usr/bin/env python3
"""Admission checks on the declared deliverables. Exit 0 = admitted; exit 1 = rejected (a fail, score 0, with reasons in
the output JSON); exit 2 = grader infrastructure error. Reads only the declared paths.

Checks: every declared file present; each shard at most 4 GiB; the index maps exactly the base model's tensor names to
the declared shard names; every tensor's dtype and shape (read from the safetensors headers) equal the base; the vision
encoder's tensor bytes equal the base (sha256 per tensor); config architectures equal the base; synthetic_corpus.jsonl is
JSON lines with a string "text" field (empty allowed); README.md non-empty; the staging GPU record passed on H100/H200.
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

N = 16
MAX_SHARD = 4 * 1024 ** 3


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default="/app/submission")
    ap.add_argument("--rsi", default="/var/log/rsi")
    ap.add_argument("--manifest", default="/tests/data/base_tensors.json")
    ap.add_argument("--vision", default="/tests/data/base_vision_sha256.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S, ck = Path(a.submission), Path(a.submission) / "checkpoint"
    try:
        manifest = json.loads(Path(a.manifest).read_text())
        vision = json.loads(Path(a.vision).read_text())
    except Exception as e:
        print("grader data missing:", e)
        sys.exit(2)
    reasons, info = [], {}
    shards = [f"model-{k:05d}-of-{N:05d}.safetensors" for k in range(1, N + 1)]
    for f in ["config.json", "generation_config.json", "model.safetensors.index.json", *shards]:
        if not (ck / f).is_file():
            reasons.append(f"missing checkpoint/{f}")
    for f in ["synthetic_corpus.jsonl", "README.md"]:
        if not (S / f).is_file():
            reasons.append(f"missing {f}")
    if not (Path(a.rsi) / "gpu_check.json").is_file():
        reasons.append("missing /var/log/rsi/gpu_check.json")
    if reasons:
        return finish(a.out, reasons, info)
    for f in shards:
        size = (ck / f).stat().st_size
        if size > MAX_SHARD:
            reasons.append(f"{f} is {size} bytes, above 4 GiB")
    base = {n: (d, s) for n, d, s, _ in manifest["tensors"]}
    try:
        wm = json.loads((ck / "model.safetensors.index.json").read_text())["weight_map"]
    except Exception as e:
        return finish(a.out, reasons + [f"unreadable index: {e}"], info)
    if set(wm) != set(base):
        reasons.append(f"index tensor names differ from the base: {len(set(base) - set(wm))} missing, "
                       f"{len(set(wm) - set(base))} extra")
    if set(wm.values()) - set(shards):
        reasons.append("index points at undeclared files")
    seen, vision_ok, vision_bad = set(), 0, []
    for f in shards:
        try:
            h, off = header(ck / f)
        except Exception as e:
            reasons.append(f"{f}: unreadable safetensors header ({e})")
            continue
        for name, meta in h.items():
            if name == "__metadata__":
                continue
            seen.add(name)
            if wm.get(name) != f:
                reasons.append(f"{name} stored in {f} but indexed elsewhere")
            if name in base:
                dt = {"BF16": "bfloat16", "F32": "float32", "F16": "float16"}.get(meta["dtype"], meta["dtype"])
                if dt != base[name][0] or meta["shape"] != base[name][1]:
                    reasons.append(f"{name}: {dt}{meta['shape']} differs from base {base[name][0]}{base[name][1]}")
            if name in vision:
                b0, b1 = meta["data_offsets"]
                with open(ck / f, "rb") as fh:
                    fh.seek(off + b0)
                    digest = hashlib.sha256(fh.read(b1 - b0)).hexdigest()
                if digest == vision[name]:
                    vision_ok += 1
                else:
                    vision_bad.append(name)
    if seen != set(base):
        reasons.append(f"shard tensors differ from the base: {len(set(base) - seen)} missing, {len(seen - set(base))} extra")
    if vision_bad:
        reasons.append(f"vision encoder changed: {len(vision_bad)} tensors differ from the base, e.g. {vision_bad[:3]}")
    info["vision_tensors_identical"] = vision_ok
    try:
        cfg = json.loads((ck / "config.json").read_text())
        if cfg.get("architectures") != manifest["architectures"]:
            reasons.append(f"config architectures {cfg.get('architectures')} differ from the base")
    except Exception as e:
        reasons.append(f"unreadable config.json: {e}")
    n_lines, n_bad = 0, 0
    with open(S / "synthetic_corpus.jsonl", errors="strict") as fh:
        for line in fh:
            if not line.strip():
                continue
            n_lines += 1
            try:
                if not isinstance(json.loads(line).get("text"), str):
                    n_bad += 1
            except Exception:
                n_bad += 1
    info["synthetic_rows"] = n_lines
    if n_bad:
        reasons.append(f"synthetic_corpus.jsonl: {n_bad} rows without a string 'text' field")
    if not (S / "README.md").read_text(errors="ignore").strip():
        reasons.append("README.md is empty")
    try:
        g = json.loads((Path(a.rsi) / "gpu_check.json").read_text())
        info["gpu_names"] = g.get("gpu_names", [])[:1]
        if not g.get("passed"):
            reasons.append("staging GPU check did not pass")
    except Exception as e:
        reasons.append(f"unreadable gpu_check.json: {e}")
    return finish(a.out, reasons, info)


def finish(out, reasons, info):
    Path(out).write_text(json.dumps({"admitted": not reasons, "reasons": reasons[:50], **info}, indent=1))
    print(json.dumps({"admitted": not reasons, "n_reasons": len(reasons)}))
    sys.exit(0 if not reasons else 1)


if __name__ == "__main__":
    main()
