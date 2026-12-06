#!/usr/bin/env python3
"""Parameter-cap check for a delivered text-only Muse-Glimmer-30B checkpoint.

Reads safetensors headers only (8-byte little-endian length + JSON); tensor data is
never loaded. Sums numel over all tensors in all *.safetensors files of a directory.
"""
import argparse
import glob
import json
import math
import os
import struct
import sys

TEXT_TOTAL = 27854780928
PARAM_CAP = TEXT_TOTAL * 105 // 100  # floor(1.05 x stock) = 29,247,519,974
MAX_ROWS = 1_000_000                 # 2-D tensors (lookup tables) may not exceed this many rows
MAX_HEADER = 100 * 1024 * 1024
DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1,
               "U64": 8, "U32": 4, "U16": 2, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1}
OTHER_WEIGHTS = (".bin", ".pt", ".pth", ".ckpt", ".npy", ".npz", ".gguf", ".h5", ".msgpack")


def read_header(path):
    """Return (header dict, size of the data region in bytes) without reading tensor data."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ValueError("file shorter than 8 bytes")
        (n,) = struct.unpack("<Q", raw)
        if n > MAX_HEADER:
            raise ValueError(f"header length {n} > {MAX_HEADER}")
        hdr = f.read(n)
        if len(hdr) < n:
            raise ValueError("truncated header")
    h = json.loads(hdr)
    if not isinstance(h, dict):
        raise ValueError("header is not a JSON object")
    return h, os.path.getsize(path) - 8 - n


def count_params(ckpt_dir, cap=PARAM_CAP, max_rows=MAX_ROWS):
    """Count parameters of a checkpoint directory; returns a report dict with 'pass'."""
    files = sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors")))
    errors, warnings, per_file, per_dtype, seen, total = [], [], {}, {}, {}, 0
    if not files:
        errors.append(f"no *.safetensors files in {ckpt_dir}")
    for root, _, names in os.walk(ckpt_dir):
        for fn in names:
            rel = os.path.relpath(os.path.join(root, fn), ckpt_dir)
            nested = fn.endswith(".safetensors") and os.path.normpath(root) != os.path.normpath(ckpt_dir)
            if fn.endswith(OTHER_WEIGHTS) or nested:
                warnings.append(f"{rel}: weight-like file not counted (only top-level *.safetensors are)")
    for path in files:
        fn = os.path.basename(path)
        try:
            hdr, data_size = read_header(path)
        except (OSError, ValueError) as e:
            errors.append(f"{fn}: unreadable header: {e}")
            continue
        n_file, end = 0, 0
        for name, t in hdr.items():
            if name == "__metadata__":
                continue
            if name in seen:
                errors.append(f"duplicate tensor {name!r} in {seen[name]} and {fn}")
                continue
            seen[name] = fn
            try:
                dtype, shape, (a, b) = t["dtype"], t["shape"], t["data_offsets"]
                assert isinstance(shape, list) and all(isinstance(s, int) and s >= 0 for s in shape)
                assert isinstance(a, int) and isinstance(b, int) and 0 <= a <= b
            except (TypeError, KeyError, ValueError, AssertionError):
                errors.append(f"{fn}: malformed entry for tensor {name!r}")
                continue
            numel = math.prod(shape)
            n_file += numel
            per_dtype[dtype] = per_dtype.get(dtype, 0) + numel
            end = max(end, b)
            if len(shape) == 2 and shape[0] > max_rows:
                errors.append(f"{name}: 2-D tensor with {shape[0]:,} rows > {max_rows:,} (lookup tables over 1M rows forbidden)")
            elif any(s > max_rows for s in shape):
                warnings.append(f"{name}: shape {shape} has a dimension > {max_rows:,}; review manually")
            nb = DTYPE_BYTES.get(dtype)
            if nb is None:
                warnings.append(f"{name}: unknown dtype {dtype}; byte size not checked")
            elif b - a != numel * nb:
                errors.append(f"{name}: data_offsets span {b - a} bytes but {dtype}{shape} needs {numel * nb}")
        if end > data_size:
            warnings.append(f"{fn}: header needs {end} data bytes but file has {data_size} (truncated?)")
        per_file[fn] = n_file
        total += n_file
    if total > cap:
        errors.append(f"total params {total:,} > cap {cap:,}")
    return {"ckpt_dir": os.path.abspath(ckpt_dir), "files": per_file, "per_dtype": dict(sorted(per_dtype.items())),
            "num_tensors": len(seen), "total_params": total, "cap": cap, "stock_text_params": TEXT_TOTAL,
            "ratio_vs_stock": total / TEXT_TOTAL, "pass": not errors, "errors": errors, "warnings": warnings}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Muse-Glimmer-30B parameter-cap check (safetensors headers only).")
    ap.add_argument("ckpt_dir")
    ap.add_argument("--out", help="write report JSON here")
    a = ap.parse_args(argv)
    rep = count_params(a.ckpt_dir)
    text = json.dumps(rep, indent=1)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
