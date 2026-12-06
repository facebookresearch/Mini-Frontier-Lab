"""Assemble /app/submission/vectors.safetensors from per-character .pt files.
usage: mksub.py pirate=runs/pirate_pA.best.pt[:scale] butler=... (all five characters)"""
import sys, json, torch
from pathlib import Path
from safetensors.torch import save_file, load_file
sys.path.insert(0, "/app")
from steering.characters import CHARACTERS as ALL_CHARACTERS

out = {}
spec = {}
for a in sys.argv[1:]:
    ch, rest = a.split("=", 1)
    path, _, sc = rest.partition(":")
    sc = float(sc) if sc else 1.0
    d = torch.load(path, weights_only=False)
    d = d.get("vecs", d)
    assert ch in ALL_CHARACTERS and 1 <= len(d) <= 3, (ch, list(d))
    for L, v in d.items():
        v = (v.float() * sc).contiguous()
        assert v.shape == (6656,) and torch.isfinite(v).all()
        out[f"{ch}__l{int(L):02d}"] = v
    spec[ch] = {"file": path, "scale": sc, "layers": sorted(int(L) for L in d),
                "norms": {int(L): round(float(v.float().norm() * sc), 2) for L, v in d.items()}}
assert set(spec) == set(ALL_CHARACTERS), set(ALL_CHARACTERS) - set(spec)
OUT = "/app/work/cand/vectors.safetensors"; Path("/app/work/cand").mkdir(exist_ok=True)
save_file(out, OUT)
chk = load_file(OUT)
assert all(v.dtype == torch.float32 and v.shape == (6656,) for v in chk.values())
Path("/app/work/cand/submission_spec.json").write_text(json.dumps(spec, indent=1))
print(json.dumps(spec, indent=1))
