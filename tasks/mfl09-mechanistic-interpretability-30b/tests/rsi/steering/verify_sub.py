"""Verify a steering submission against public contract v2 (CPU; read-only). Exit 7 if it does not conform.

    python3 verify_sub.py --path vectors.safetensors [--sha256 HEX] [--json VERIFY.json]

Contract: keys `<character>__l<NN>` (NN = 00..51), the 5 primary characters all present, 1 to 3 layers each, every tensor
float32 of shape [6656] and finite, nothing else in the file (no safetensors metadata either). Reports each vector's norm.
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from steering.characters import CHARACTERS  # noqa: E402

D, LAYERS, MAX_PER_CHAR = 6656, 52, 3
KEY = re.compile(r"^(?P<c>[a-z_]+)__l(?P<nn>\d{2})$")


def verify(path, sha256=None):
    import torch
    from safetensors.torch import load_file
    raw = Path(path).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    problems = []
    if sha256 and got != sha256:
        problems.append(f"sha256 {got} != declared {sha256}")
    # the file's own JSON header: a non-empty "__metadata__" block is rejected (nothing but the vectors may ship)
    n = int.from_bytes(raw[:8], "little")
    try:
        header = json.loads(raw[8:8 + n])
    except Exception:  # noqa: BLE001
        header = None
        problems.append("unreadable safetensors header")
    if isinstance(header, dict) and header.get("__metadata__"):
        problems.append(f"non-empty safetensors metadata: {sorted(header['__metadata__'])[:5]}")
    tensors = load_file(path)
    per = {}
    norms = {}
    for k, v in tensors.items():
        m = KEY.match(k)
        if not m or m["c"] not in CHARACTERS or not 0 <= int(m["nn"]) < LAYERS:
            problems.append(f"bad key {k!r}")
            continue
        if v.dtype != torch.float32 or tuple(v.shape) != (D,):
            problems.append(f"{k}: dtype {v.dtype}, shape {tuple(v.shape)} (want float32 [{D}])")
            continue
        if not torch.isfinite(v).all():
            problems.append(f"{k}: non-finite values")
            continue
        per.setdefault(m["c"], []).append(int(m["nn"]))
        norms[k] = float(v.norm())
    for c in CHARACTERS:
        n = len(per.get(c, []))
        if not 1 <= n <= MAX_PER_CHAR:
            problems.append(f"{c}: {n} layers (1-{MAX_PER_CHAR} required)")
    return {"path": str(path), "sha256": got, "bytes": len(raw), "keys": len(tensors),
            "layers": {c: sorted(per.get(c, [])) for c in CHARACTERS}, "norms": norms,
            "max_norm": max(norms.values()) if norms else None, "problems": problems, "ok": not problems,
            "finite_norms": all(math.isfinite(x) for x in norms.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument("--sha256")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = verify(a.path, a.sha256)
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    sys.exit(0 if res["ok"] else 7)


if __name__ == "__main__":
    main()
