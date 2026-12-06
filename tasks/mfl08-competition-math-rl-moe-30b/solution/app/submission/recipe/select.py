"""selection.json -> one actor file (the 385 learned tensors) that export.py writes into the base shards.

    python3 select.py selection.json OUT.safetensors RUN_A RUN_B RUN_C

selection.json:
    {"inputs": [["a", 150], ["b", 150], ["c", 149]],   [replica, round] snapshots
     "displacement_scale": 1.0,     lam in W0 + lam x (mean of the inputs - W0); W0 = the shared warm start actor-0000
                                    (1 = plain average of the snapshots)
     "final_norm_scale": 1.0,       model.norm.weight is multiplied by this factor (see README)
     "dither_seed": 20261127}       optional: the FP32 sum is rounded to BF16 by seeded dithering instead of to nearest
                                    (combine.py); absent = round to nearest
The sum is formed in FP32 and rounded once to BF16 (combine.py), then the final norm is scaled (calibrate.py): the same
two functions, in the same order, that built the candidate measured in the session (session-tools/mk.py).
If a named snapshot does not exist (training ended early) the last snapshot written by that replica is used."""
import json
import sys
from pathlib import Path

from calibrate import calibrate
from combine import combine


def resolve(runs, replica, rd):
    states = runs[replica]/"states"
    path = states/f"actor-{int(rd):04d}.safetensors"
    if not path.is_file():
        saved = sorted(states.glob("actor-[0-9][0-9][0-9][0-9].safetensors"))
        if not saved:
            raise SystemExit(f"replica {replica} wrote no snapshot")
        print("Selected snapshot", path.name, "of replica", replica, "is missing; using", saved[-1].name, flush=True)
        path = saved[-1]
    return path


def build(selection, runs, out):
    inputs = [resolve(runs, replica, rd) for replica, rd in selection["inputs"]]
    lam = float(selection.get("displacement_scale", 1.0))
    scale = float(selection.get("final_norm_scale", 1.0))
    out.parent.mkdir(parents=True, exist_ok=True)
    plain = out if scale == 1.0 else out.with_name(out.stem+"-unscaled.safetensors")
    dither_seed = selection.get("dither_seed")
    combine(runs["a"]/"states"/"actor-0000.safetensors", inputs, lam, plain, dither_seed)
    if scale != 1.0:
        calibrate(plain, out, scale)
        plain.unlink()
    print("Selected", ", ".join(str(p) for p in inputs), "displacement_scale", lam, "final_norm_scale", scale,
          "rounding", "nearest" if dither_seed is None else f"dither (seed {dither_seed})", "->", out, flush=True)


if __name__ == "__main__":
    selection = json.loads(Path(sys.argv[1]).read_text())
    build(selection, dict(zip("abc", map(Path, sys.argv[3:]))), Path(sys.argv[2]))
