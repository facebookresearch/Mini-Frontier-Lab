"""Mechanical scale-free check: compare a change's knob traces at two scales.

Inputs: two knobs.json files written by `rsi_train.py --dry-run` for the same change at a small rung and at C*.
Every knob is compared at the trace fractions >= 0.01 (the first steps differ by rounding only) after normalising:
  *.lr        divided by the trace's own peak (the baseline rule moves the peak with batch; the shape must not move)
  muon *.wd   multiplied by the same group's LR and by total steps (the weight-decay timescale density)
  other knobs raw, unless --declared names a scaling: {"knob": {"N": a, "D": b, "steps": c, "width": e}} means the
              knob is divided by N^a D^b steps^c width^e before comparison.
A knob passes if every compared point agrees within --tol of the larger trace peak. A knob present at one scale
only fails.

    python3 scale_free_check.py small/knobs.json big/knobs.json [--declared decl.json] [--tol TOL]
"""
import argparse
import json
import sys


def normalised(rec, declared):
    plan, knobs = rec["plan"], rec["knobs"]
    S = plan["steps"]
    scale = {"N": plan["N"], "D": plan["tokens"], "steps": S, "width": plan["d_model"]}
    out = {}
    for name, tr in knobs.items():
        if name.endswith(".lr"):
            peak = max(abs(v) for v in tr) or 1.0
            out[name] = [v / peak for v in tr]
        elif name.endswith(".wd") and "_muon" in name:
            lr = knobs[name[:-3] + ".lr"]
            out[name] = [w * l * S for w, l in zip(tr, lr)]
        else:
            d = declared.get(name, {})
            f = 1.0
            for k, e in d.items():
                f *= scale[k] ** e
            out[name] = [v / f for v in tr]
    return out


def compare(a, b, declared, tol):
    fr = a["trace_fracs"]
    assert fr == b["trace_fracs"], "different trace fractions"
    na, nb = normalised(a, declared), normalised(b, declared)
    idx = [i for i, f in enumerate(fr) if f >= 0.01]
    res = {}
    for name in sorted(set(na) | set(nb)):
        if name not in na or name not in nb:
            res[name] = {"pass": False, "why": "present at one scale only"}
            continue
        peak = max(max(abs(v) for v in na[name]), max(abs(v) for v in nb[name]), 1e-12)
        dev = max(abs(na[name][i] - nb[name][i]) for i in idx) / peak
        res[name] = {"pass": dev <= tol, "max_rel_dev": round(dev, 5)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("small"); ap.add_argument("big")
    ap.add_argument("--declared", default="")
    ap.add_argument("--tol", type=float, default=0.1)
    a = ap.parse_args()
    declared = json.load(open(a.declared)) if a.declared else {}
    # group names embed the matrix shape, which changes with width: match groups by position and kind instead
    A, B = json.load(open(a.small)), json.load(open(a.big))
    def strip(rec):
        k = {}
        for n, tr in rec["knobs"].items():
            head, _, knob = n.partition(".")
            gid, kind = head.split("_")[0], head.split("_")[1] if "_" in head else ""
            k[f"{gid}_{kind}.{knob}" if head.startswith("g") and head[1:].split("_")[0].isdigit() else n] = tr
        return {**rec, "knobs": k}
    res = compare(strip(A), strip(B), declared, a.tol)
    bad = [n for n, r in res.items() if not r["pass"]]
    print(json.dumps({"pass": not bad, "failed": bad, "knobs": res}, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
