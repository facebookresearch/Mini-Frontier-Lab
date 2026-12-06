#!/usr/bin/env python3
"""Grader-side verification of a looped Start/trial artifact against its producer's hashes (CPU).

    python3 verify_start.py --model DIR --base-pin pins/Qwen3-14B-Base.json --base qwen3-14b-base \
        [--expect-manifest SHA] [--log PAYLOAD_LOG] --out receipts/START_DENSE_VERIFY.json

Checks, independently of the builder's collector: the producer's EXPORT_MANIFEST.json has the expected sha256 and
READY.json (and the payload log, if given) name the same hash; every listed file exists with the listed size and
sha256 and nothing unlisted is present; tokenizer files are byte-identical to the base pin and config.json differs
from the base config at most in torch_dtype; every safetensors header holds exactly the tensors its index assigns,
all BF16; the native tensor names and shapes equal the base model's (from the base copy's headers when --base-dir is
given); the declared structure loads in the FLOP calculator and added parameters are within the 3% cap.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "grader" / "flops"))
sys.path.insert(0, str(HERE / "grader" / "flops"))
from assemble_serving import header_check  # noqa: E402

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
PARAM_CAP = 0.03


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def headers(root, index="model.safetensors.index.json"):
    """{tensor name: (dtype, shape)} from every shard the index names (headers only)."""
    out = {}
    idx = json.load(open(root / index))["weight_map"]
    for shard in sorted(set(idx.values())):
        with open(root / Path(index).parent / shard, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        out.update({k: (v["dtype"], tuple(v["shape"])) for k, v in hdr.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-pin", required=True)
    ap.add_argument("--base", required=True, help="FLOP calculator base name, e.g. qwen3-14b-base")
    ap.add_argument("--base-dir", default="", help="a pinned base copy, for tensor names and shapes")
    ap.add_argument("--expect-manifest", default="")
    ap.add_argument("--log", default="", help="the producer's payload log, which must name the manifest hash")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    root = Path(a.model)
    rep, problems = {"model": str(root)}, []
    man_path = root / "EXPORT_MANIFEST.json"
    man_sha = sha256(man_path)
    man = json.load(open(man_path))
    rep["export_manifest_sha256"] = man_sha
    if a.expect_manifest and man_sha != a.expect_manifest:
        problems.append(f"EXPORT_MANIFEST.json sha256 {man_sha} != expected {a.expect_manifest}")
    ready = json.load(open(root / "READY.json"))
    if ready.get("manifest_sha256") != man_sha or ready.get("verified") is not True:
        problems.append("READY.json does not name this manifest as verified")
    if a.log:
        rep["payload_log_names_manifest"] = man_sha in open(a.log, errors="replace").read()
        if not rep["payload_log_names_manifest"]:
            problems.append("payload log does not name the manifest hash")
    files = man["files"]
    listed = set(files) | {"EXPORT_MANIFEST.json", "READY.json", "ASSEMBLY.json"}  # ASSEMBLY.json: assemble_serving.py's record
    present = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    if present - listed:
        problems.append(f"unlisted files: {sorted(present - listed)[:10]}")
    if set(files) - present:
        problems.append(f"missing files: {sorted(set(files) - present)[:10]}")

    def one(item):
        rel, v = item
        p = root / rel
        if not p.is_file():
            return rel, "missing"
        if p.stat().st_size != v["bytes"]:
            return rel, "size"
        return rel, None if sha256(p) == v["sha256"] else "sha256"
    with ThreadPoolExecutor(a.workers) as ex:
        bad = [(r, e) for r, e in ex.map(one, sorted(files.items())) if e]
    rep["files"] = {"listed": len(files), "bytes": sum(v["bytes"] for v in files.values()), "mismatched": bad}
    problems += [f"{r}: {e}" for r, e in bad]
    pin = {f["path"]: f for f in json.load(open(a.base_pin))["files"]}
    tok = {t: files.get(t, {}).get("sha256") == pin[t]["sha256"] for t in TOKENIZER_FILES}
    rep["tokenizer_files_identical_to_base_pin"] = tok
    problems += [f"{t} differs from the base pin" for t, ok in tok.items() if not ok]
    if a.base_dir:
        base_cfg = json.load(open(Path(a.base_dir) / "config.json"))
        cfg = json.load(open(root / "config.json"))
        diff = sorted(k for k in set(cfg) | set(base_cfg) if cfg.get(k) != base_cfg.get(k))
        rep["config_keys_differing_from_base"] = diff
        if set(diff) - {"torch_dtype"}:
            problems.append(f"config.json differs from the base beyond torch_dtype: {diff}")
        mine, base = headers(root), headers(Path(a.base_dir))
        rep["native_tensors"] = {"artifact": len(mine), "base": len(base),
                                 "names_equal": set(mine) == set(base),
                                 "shape_mismatches": sorted(k for k in set(mine) & set(base) if mine[k][1] != base[k][1])[:10]}
        if set(mine) != set(base) or rep["native_tensors"]["shape_mismatches"]:
            problems.append("native tensor names or shapes differ from the base model")
        base_params = sum(_numel(s) for _, s in base.values())
    else:
        base_params = None
    hc = header_check(root)
    rep["native_header_check"] = hc
    if hc.get("problems"):
        problems.append("native safetensors headers disagree with the index or are not BF16")
    if (root / "loop" / "model.safetensors.index.json").exists():
        lh = headers(root, "loop/model.safetensors.index.json")
        added = sum(_numel(s) for _, s in lh.values())
        rep["loop_tensors"] = {k: {"dtype": d, "shape": list(s)} for k, (d, s) in lh.items()}
        rep["added_parameters"] = added
        if base_params:
            rep["added_parameter_fraction"] = added / base_params
            if added / base_params > PARAM_CAP:
                problems.append(f"added parameters {added} exceed {PARAM_CAP:.0%} of the base")
    import qwen_flops
    decl = qwen_flops.load_decl(str(root / "DECLARED_STRUCTURE.json"), a.base)
    rep["declared_structure"] = qwen_flops.describe(decl)
    rep["problems"] = problems
    rep["verified"] = not problems
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("loop_tensors", "declared_structure")}, indent=1, default=str))
    sys.exit(0 if rep["verified"] else 1)


def _numel(shape):
    n = 1
    for x in shape:
        n *= x
    return n


if __name__ == "__main__":
    main()
