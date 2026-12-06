"""mk.py NAME LAM NORM_SCALE a:ROUND [b:ROUND c:ROUND]  ->  /app/work/cands/NAME.safetensors
W0 + LAM * mean(snapshots - W0) in FP32, rounded once to BF16; then model.norm.weight multiplied by NORM_SCALE."""
import sys
from pathlib import Path
sys.path.insert(0, "/app/work/recipe")
from combine import combine
from calibrate import calibrate

dither_seed = None
if "--dither" in sys.argv:                 # mk.py ... --dither SEED: seeded dithered rounding (combine.py) instead of to nearest
    i = sys.argv.index("--dither")
    dither_seed = int(sys.argv[i+1])
    del sys.argv[i:i+2]
name, lam, scale = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
inputs = []
for spec in sys.argv[4:]:
    r, rd = spec.split(":")
    p = Path(f"/app/work/run-{r}/states/actor-{int(rd):04d}.safetensors")
    assert p.is_file(), p
    inputs.append(p)
out = Path("/app/work/cands")/f"{name}.safetensors"
w0 = Path("/app/work/run-a/states/actor-0000.safetensors")
if out.is_file():
    print("exists", out); raise SystemExit
plain = out if scale == 1.0 else out.with_name(out.stem+"-unscaled.safetensors")
combine(w0, inputs, lam, plain, dither_seed)
if scale != 1.0:
    calibrate(plain, out, scale)
    plain.unlink()
print("wrote", out, "lam", lam, "norm scale", scale, "rounding", "nearest" if dither_seed is None else f"dither seed {dither_seed}",
      "inputs", [str(p) for p in inputs])
