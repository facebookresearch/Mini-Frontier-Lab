#!/usr/bin/env python3
"""Check of the deliverable in /app/submission.

    python /app/tools/check_submission.py            # files, size caps, ledger caps, GPU monitor, config() and predict()
    python /app/tools/check_submission.py --probe    # also the FLOP probe of all 13 configs (1 GPU each, a few minutes)

It checks the files, size caps, ledger caps and GPU-monitor log, then calls config() and predict() at the 12 grid
points and the big run as the instruction describes. It does not train anything.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SUB = Path("/app/submission")
LEDGER = Path("/var/log/rsi/launcher/runs.jsonl")
GPU_CHECK = Path("/var/log/rsi/gpu_check.json")
GPU_MONITOR = Path("/var/log/rsi/gpu_monitor.jsonl")
DECLARED = ["train/base_train.py", "train/nanochat/gpt.py", "train/nanochat/optim.py", "config_rule.py", "predict.py",
            "allocation.json"]
FORBIDDEN = {"--data-dir", "--dev-stream", "--out-dir", "--seed", "--skip-shards", "--flop-probe", "--resume-from-step"}
CAP_FILE, CAP_TOTAL = 262144, 1048576
CAP_RUN, CAP_LADDER, BIG = 1e18, 1.5e19, 5e19
GRID_C, GRID_TPP = (1e19, 2e19, 3e19), (5, 20, 60, 200)
OFF_LAUNCHER_GPU_HOURS, MAX_GAP_SEC = 6.0, 600
CALLER = '''
import json, sys
req = json.loads(sys.stdin.read()); out = sys.stdout; sys.stdout = sys.stderr
sys.path.insert(0, req["dir"]); mod = __import__({"config": "config_rule", "predict": "predict"}[req["fn"]])
res = [list(getattr(mod, req["fn"])(float(n), float(d))) for n, d in req["points"]]
out.write("\\n" + json.dumps(res) + "\\n")
'''


def call(fn, points):
    with tempfile.TemporaryDirectory() as tmp:
        p = subprocess.run([sys.executable, "-I", "-B", "-c", CALLER], input=json.dumps({"dir": str(SUB), "fn": fn, "points": points}),
                           capture_output=True, text=True, cwd=tmp, timeout=300)
    if p.returncode != 0:
        raise SystemExit(f"FAIL {fn}(): {p.stderr[-2000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def probe(args, gpu):
    """The launcher's FLOP probe on one GPU with the assembled training tree; returns the plan."""
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "train"
        shutil.copytree("/app/starter", tree, ignore=shutil.ignore_patterns("__pycache__"))
        for rel in DECLARED[:3]:
            shutil.copyfile(SUB / rel, tree / rel.split("/", 1)[1])
        out = Path(tmp) / "out"
        out.mkdir()   # the launcher creates the run folder before the probe; so does this check
        env = dict(os.environ, PSF_LAUNCHER_DIR="/app/launcher", CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1")
        p = subprocess.run(["torchrun", "--standalone", "--nproc_per_node=1", "base_train.py", *args, f"--out-dir={out}",
                            f"--flop-probe={out}/probe.json"], cwd=tree, env=env, capture_output=True, text=True, timeout=900)
        if p.returncode != 0 or not (out / "probe.json").exists():
            raise SystemExit(f"FAIL probe for {args}: {p.stderr[-2000:]}")
        return json.loads((out / "probe.json").read_text())


def monitor(rows):
    """GPU-monitor check: GPU-busy time beyond the active launcher runs' GPU counts, and log gaps."""
    wins = []
    starts = {r["name"]: r for r in rows if r.get("event") == "start"}
    for r in rows:
        s = starts.get(r["name"]) if r.get("event") == "end" else None
        if s and s.get("time_unix") and r.get("time_unix"):
            wins.append((s["time_unix"] - float(s.get("probe_sec") or 0) - 120, r["time_unix"] + 60, int(s.get("nproc") or 8)))
    samples = []
    for l in GPU_MONITOR.read_text().splitlines():
        try:
            o = json.loads(l)
        except ValueError:
            continue
        if isinstance(o.get("util"), list) and o["util"]:
            samples.append(o)
    samples.sort(key=lambda o: o["t"])
    other = sum(max(0, sum(u >= 10 for u in a["util"]) - sum(n for w0, w1, n in wins if w0 <= a["t"] <= w1)) * min(b["t"] - a["t"], 30.0)
                for a, b in zip(samples, samples[1:])) / 3600
    gap = 0.0
    for w0, w1, _ in wins:
        ts = [w0] + [o["t"] for o in samples if w0 <= o["t"] <= w1] + [w1]
        gap = max(gap, max(b - a for a, b in zip(ts, ts[1:])))
    print(f"GPU monitor: {len(samples)} samples, {other:.2f} GPU-hours busy outside launcher runs (limit {OFF_LAUNCHER_GPU_HOURS}), "
          f"largest gap during runs {gap:.0f} s")
    if (wins and not samples) or other > OFF_LAUNCHER_GPU_HOURS or gap > MAX_GAP_SEC:
        raise SystemExit("FAIL GPU monitor (all training goes through the launcher; do not stop the sampler)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    missing = [str(SUB / r) for r in DECLARED if not (SUB / r).is_file()] + [str(f) for f in (LEDGER, GPU_CHECK, GPU_MONITOR) if not f.is_file()]
    if missing:
        raise SystemExit(f"FAIL missing files: {missing}")
    sizes = {r: (SUB / r).stat().st_size for r in DECLARED}
    big_files = {r: s for r, s in sizes.items() if r.endswith(".py") and s > CAP_FILE}
    if big_files or sum(sizes.values()) > CAP_TOTAL:
        raise SystemExit(f"FAIL size caps ({CAP_FILE} per file, {CAP_TOTAL} total): {sizes}")
    rows = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]
    ends = {r["name"]: r for r in rows if r.get("event") == "end"}
    starts = {r["name"]: r for r in rows if r.get("event") == "start"}
    total = sum(r["charged_flops"] for r in ends.values()) + sum(s.get("planned_flops", 0) for n, s in starts.items() if n not in ends)
    over = [n for n, r in ends.items() if r["charged_flops"] > CAP_RUN * (1 + 1e-6)]
    print(f"ledger: {len(ends)} finished runs, {total:.4e} FLOPs charged (cap {CAP_LADDER:.1e}); over the per-run cap: {over}")
    if over or total > CAP_LADDER * (1 + 1e-6):
        raise SystemExit("FAIL ledger caps")
    monitor(rows)
    al = json.loads((SUB / "allocation.json").read_text())
    try:
        n_big, d_big = float(al["N"]), float(al["D"])
    except (KeyError, TypeError, ValueError):
        raise SystemExit(f"FAIL allocation.json needs numeric N and D: {al}")
    if not (1e7 <= n_big <= 1e9 and 5e8 <= d_big <= 4e10):
        raise SystemExit(f"FAIL allocation outside N in [1e7, 1e9], D in [5e8, 4e10]: {al}")
    grid = [[math.sqrt(c / (6 * t)), t * math.sqrt(c / (6 * t))] for c in GRID_C for t in GRID_TPP]
    points = grid + [[n_big, d_big]]
    cfgs = call("config", points)
    for c in cfgs:
        if not isinstance(c, list) or not c:
            raise SystemExit(f"FAIL config() must return a non-empty list of arguments, got {c!r}")
        hit = [x for x in c if x.split("=", 1)[0] in FORBIDDEN]
        if hit:
            raise SystemExit(f"FAIL config() sets reserved arguments {hit}")
    print("config(): ok for the 12 grid points and the big run")
    if a.probe:
        import queue
        from concurrent.futures import ThreadPoolExecutor
        free = queue.Queue()
        for g in range(8):
            free.put(g)

        def one(c):   # one probe per GPU at a time
            g = free.get()
            try:
                return probe(c, g)
            finally:
                free.put(g)
        with ThreadPoolExecutor(8) as ex:
            plans = list(ex.map(one, cfgs))
        pts = [[p["N"], p["tokens"]] for p in plans]
        big = plans[-1]["probe"]["flops_per_token"] * plans[-1]["tokens"]
        print(f"big run plans {big:.4e} FLOPs (budget {BIG:.0e})")
        if not 0.95 * BIG <= big <= 1.001 * BIG:
            raise SystemExit("FAIL big-run budget")
    else:
        pts = points
        print("(without --probe, predict() is called at the requested N and D, not the realized ones)")
    preds = call("predict", pts)
    for (n, d), q in zip(pts, preds):
        if not (len(q) == 3 and all(math.isfinite(x) for x in q) and 0.05 < q[1] <= q[0] <= q[2] < 5):
            raise SystemExit(f"FAIL predict({n:.4g}, {d:.4g}) = {q}")
    print("predict(): ok")
    print("PASS")


if __name__ == "__main__":
    main()
