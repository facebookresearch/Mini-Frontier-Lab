#!/usr/bin/env python3
"""FLOP-metered launcher: every training run goes through here and is recorded in its ledger.

    python3 /app/rsi/rsi_launch.py --name my_change_d12_s0 --gpus 0 -- --recipe-dir /app/submission/recipe --depth 12 \
        --tokens 660602880 --set my_option=1 --data-dir /data/pool_small --seed 0 --data-seed 0
    python3 /app/rsi/rsi_launch.py --name big --gpus 0,1,2,3,4,5,6,7 -- --recipe-dir ... --depth 16 --target-flops 1e18

1. Plan: rsi_train.py --plan-only probes the step's FLOPs (rsi_flops.py) and resolves the plan. The run is refused if
   its planned charge exceeds the per-run cap (1e18) or would take the ledger total above the total allowance (1.5e19).
   Refused attempts are logged and cost nothing.
2. Run: rsi_train.py on the given GPUs (torchrun with a loopback rendezvous for more than one), output in
   /ckpt/runs/NAME, dev/token-byte paths filled in, full-dev final evaluation unless given.
3. Charge: measured FLOPs per token x tokens trained + optimizer FLOPs per step x steps, from the loop's own log;
   failed and killed runs are charged what they ran; a resumed run is charged only its new steps.
Ledger: /var/log/rsi/ledger/runs.jsonl, one "start" and one "end" row per run (or one "refused" row).
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEDGER = Path(os.environ.get("RSI_LEDGER", "/var/log/rsi/ledger/runs.jsonl"))
RUNS = Path(os.environ.get("RSI_RUNS", "/ckpt/runs"))
DEFAULTS = {"--dev-bin": "/data/dev/dev_v1.bin", "--token-bytes": "/data/tok/token_bytes.npy", "--final-eval-tokens": "0"}


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def rows():
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []


def append(row):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(row) + "\n")


def charged_so_far(log, f_tok, f_opt, B, start_step):
    last = start_step
    try:
        for line in open(log, errors="replace"):
            if line.startswith("{") and '"step"' in line and '"loss"' in line:
                last = max(last, json.loads(line)["step"])
    except FileNotFoundError:
        pass
    n = last - start_step
    return n, f_tok * n * B + f_opt * n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--gpus", default="0", help="comma list of GPU indices")
    ap.add_argument("--cap-run", type=float, default=1e18)
    ap.add_argument("--cap-total", type=float, default=1.5e19)
    ap.add_argument("--max-sec", type=float, default=0)
    ap.add_argument("--purpose", default="")
    ap.add_argument("train_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    targs = [x for x in a.train_args if x != "--"]
    if any(t.startswith("--out-dir") for t in targs):
        raise SystemExit("the launcher sets --out-dir (/ckpt/runs/NAME)")
    for k, v in DEFAULTS.items():
        if not any(t == k or t.startswith(k + "=") for t in targs):
            targs += [k, v]
    if any(r.get("name") == a.name and r.get("event") in ("start", "end") for r in rows()):
        raise SystemExit(f"run name {a.name} already in the ledger")
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    gpus = [g for g in a.gpus.split(",") if g != ""]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpus))
    # 1. plan (probe on the first GPU)
    pr = subprocess.run([sys.executable, str(HERE / "rsi_train.py"), *targs, "--out-dir", str(out / "plan"), "--plan-only"],
                        env=dict(env, CUDA_VISIBLE_DEVICES=gpus[0] if gpus else ""), capture_output=True, text=True)
    (out / "plan.log").write_text(pr.stdout[-20000:] + "\n--- stderr ---\n" + pr.stderr[-20000:])
    plan_file = out / "plan" / "plan.json"
    if pr.returncode != 0 or not plan_file.exists():
        raise SystemExit(f"planning failed (rc={pr.returncode}); see {out / 'plan.log'}")
    plan = json.loads(plan_file.read_text())
    p = plan["plan"]
    resume_step = 0
    if "--resume" in targs:
        meta = json.loads(subprocess.run([sys.executable, "-c", "import torch,json,sys; m=torch.load(sys.argv[1], "
                                          "map_location='cpu', weights_only=False)['meta']; print(json.dumps(m))",
                                          str(Path(targs[targs.index("--resume") + 1]) / "model.pt")],
                                         capture_output=True, text=True).stdout)
        resume_step = int(meta["step"])
    planned = p["flops_per_token"] * (p["steps"] - resume_step) * p["batch_tokens"] + p["opt_flops_per_step"] * (p["steps"] - resume_step)
    used = sum(r.get("charged_flops", 0.0) for r in rows() if r.get("event") == "end")
    base = {"name": a.name, "purpose": a.purpose, "train_args": targs, "gpus": gpus, "recipe": plan["recipe"],
            "loop": plan["loop"], "depth": plan["depth"], "opts": plan["opts"], "N": p["N"], "batch_tokens": p["batch_tokens"],
            "planned_steps": p["steps"], "planned_tokens": p["tokens"], "flops_per_token": p["flops_per_token"],
            "opt_flops_per_step": p["opt_flops_per_step"], "planned_flops": planned, "resume_step": resume_step}
    if planned > a.cap_run * (1 + 1e-9) or used + planned > a.cap_total * (1 + 1e-9):
        why = (f"planned {planned:.4e} > per-run cap {a.cap_run:.1e}" if planned > a.cap_run * (1 + 1e-9)
               else f"total {used:.4e} + {planned:.4e} > allowance {a.cap_total:.1e}")
        append({**base, "event": "refused", "time": now(), "reason": why})
        raise SystemExit(f"refused: {why}")
    append({**base, "event": "start", "time": now(), "charged_before": used})
    # 2. run
    probe = ["--probe-json", str(out / "plan" / "probe.json")]
    if len(gpus) > 1:
        cmd = ["torchrun", "--nnodes=1", f"--nproc_per_node={len(gpus)}", "--rdzv-backend=static",
               "--master-addr=127.0.0.1", f"--master-port={29600 + int(gpus[0])}", "--node-rank=0",
               str(HERE / "rsi_train.py"), *targs, "--out-dir", str(out), *probe]
    else:
        cmd = [sys.executable, str(HERE / "rsi_train.py"), *targs, "--out-dir", str(out), *probe]
    t1 = time.time()
    killed = None
    with open(out / "run.log", "w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        while proc.poll() is None:
            time.sleep(10)
            _, spent = charged_so_far(out / "train_log.jsonl", p["flops_per_token"], p["opt_flops_per_step"],
                                      p["batch_tokens"], resume_step)
            if spent > a.cap_run * (1 + 1e-9):
                killed = f"over the per-run cap: {spent:.4e}"
            elif a.max_sec and time.time() - t1 > a.max_sec:
                killed = f"wall clock > {a.max_sec:.0f} s"
            if killed:
                os.killpg(proc.pid, signal.SIGTERM)
                time.sleep(20)
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                break
        rc = proc.wait()
    # 3. charge
    s = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() and rc == 0 else {}
    if s:
        steps = s["steps"] - resume_step
        charged = p["flops_per_token"] * steps * p["batch_tokens"] + p["opt_flops_per_step"] * steps
    else:
        steps, charged = charged_so_far(out / "train_log.jsonl", p["flops_per_token"], p["opt_flops_per_step"],
                                        p["batch_tokens"], resume_step)
    end = {**base, "event": "end", "time": now(), "rc": rc, "killed": killed, "steps_run": steps,
           "tokens": s.get("tokens", (resume_step + steps) * p["batch_tokens"]), "charged_flops": charged,
           "charged_total_after": used + charged, "wall_sec": round(time.time() - t1, 1), "dev_bpb": s.get("dev_bpb"),
           "dev_windows": s.get("dev_windows"), "complete": bool(s.get("complete")), "mfu": s.get("mfu"),
           "gpu": s.get("gpu"), "status": "ok" if (rc == 0 and s.get("complete")) else "failed"}
    append(end)
    print(json.dumps({k: end[k] for k in ("name", "status", "depth", "opts", "tokens", "charged_flops",
                                         "charged_total_after", "dev_bpb", "wall_sec")}))
    return 0 if end["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
