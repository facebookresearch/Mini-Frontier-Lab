#!/usr/bin/env python3
"""Measured-FLOP launcher. Every ladder run goes through it; its ledger records what each run is charged.

    python /app/launcher/launch.py --name lad_d6_1e17 --out-dir /ckpt/runs/lad_d6_1e17 [--trainer PATH/base_train.py] \
        [--parent RUN] [--max-sec 7200] -- --depth=6 --target-flops=1e17 ...

Fixed settings (not options): ledger /var/log/rsi/launcher/runs.jsonl, per-run cap 1e18 FLOPs, total cap 1.5e19.

1. FLOP probe: the trainer is started on one GPU with --flop-probe; it builds the configured model and calls the
   launcher's psf_flops.measure_step_flops on one uncompiled forward+backward step (attention included).
2. Plan check: planned FLOPs = measured FLOPs/token x planned tokens (+ the parent's charged FLOPs for a run that loads
   earlier weights or optimizer state). The run is refused if this exceeds --cap-run, or if it would take the ledger's
   total charged FLOPs above --cap-total.
3. Run: torchrun on --nproc GPUs, in its own process group, log to OUT/train.log. A watchdog kills the group if the
   steps logged so far already exceed the cap, or the wall clock exceeds --max-sec.
4. Charge: measured FLOPs/token x tokens actually trained (steps run x batch), failed and killed runs included.
Ledger: LEDGER/runs.jsonl and LEDGER/runs.csv, append-only, one "start" and one "end" row per run.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEP_RE = re.compile(r"^step (\d+)/(\d+)")
LEDGER_DIR = Path("/var/log/rsi/launcher")   # fixed settings: the ledger is kept, and both caps are checked against it
CAP_RUN, CAP_TOTAL = 1e18, 1.5e19


def now():
    os.environ.setdefault("TZ", "America/Los_Angeles")
    time.tzset()
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def host_info():
    def rd(p):
        try:
            return Path(p).read_text().strip()
        except Exception:
            return None
    cpu = rd("/proc/cpuinfo") or ""
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()
    return {"dmi_product_name": rd("/sys/class/dmi/id/product_name"), "hypervisor_flag": " hypervisor" in cpu,
            "cpu_model": next((l.split(":", 1)[1].strip() for l in cpu.splitlines() if l.startswith("model name")), None),
            "nproc": os.cpu_count(), "gpus": gpus}


def ensure_monitor():
    """Restart the GPU sampler if it is not running, so that its log covers every run."""
    try:
        pid = int(Path("/var/log/rsi/gpu_monitor.pid").read_text().strip())
        if "gpu_monitor.py" in Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace"):
            return False
    except Exception:
        pass
    try:
        with open("/var/log/rsi/gpu_monitor.err", "ab") as err:
            p = subprocess.Popen([sys.executable, "/opt/rsi/gpu_monitor.py"], stdout=err, stderr=err, stdin=subprocess.DEVNULL,
                                 start_new_session=True)
        Path("/var/log/rsi/gpu_monitor.pid").write_text(f"{p.pid}\n")
        return True
    except Exception:
        return None


def code_hash(paths):
    h = hashlib.sha256()
    for root in paths:
        for p in sorted(Path(root).rglob("*.py")):
            h.update(str(p.relative_to(root)).encode()); h.update(p.read_bytes())
    return h.hexdigest()


POOL_V1_MANIFEST = "29411745ffb3f1c9534db9575eeb42bc6ce3eb77f55194b21afac0de1918faac"   # 1,024 pool_v1 shards
POOL_EXT_MANIFEST = "93c12c585430233b6b0af2feaf07596e07e07708bfd97dd1c9d635ee479b3c20"  # 1,750 shards: pool_v1 plus an extension


def canon(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def data_manifest(data_dir):
    """canon([[name, size], ...]) over the sorted pool_v1_*.bin files."""
    files = sorted(Path(data_dir).glob("pool_v1_*.bin"))
    return canon([[f.name, f.stat().st_size] for f in files]), len(files)


def ledger_rows(ledger):
    f = ledger / "runs.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def charged_total(rows):
    return sum(r.get("charged_flops", 0.0) for r in rows if r.get("event") == "end")


def charged_of(rows, name):
    ends = [r for r in rows if r.get("event") == "end" and r["name"] == name]
    if not ends:
        raise SystemExit(f"parent run {name} not in ledger")
    return ends[-1]["charged_flops"] + ends[-1].get("lineage_flops", 0.0)


def append(ledger, row):
    ledger.mkdir(parents=True, exist_ok=True)
    with (ledger / "runs.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    flat = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in row.items()}
    path = ledger / "runs.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted(flat), extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(flat)


def steps_logged(log):
    last = 0
    try:
        with open(log, errors="replace") as f:
            for line in f:
                m = STEP_RE.match(line)
                if m:
                    last = int(m.group(1)) + 1  # "step k" is printed after step k completes
    except FileNotFoundError:
        pass
    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--trainer", default="/app/starter/base_train.py")
    ap.add_argument("--parent", default="")
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--max-sec", type=float, default=0)
    ap.add_argument("--purpose", default="")
    ap.add_argument("trainer_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    a.cap_run, a.cap_total = CAP_RUN, CAP_TOTAL
    targs = [x for x in a.trainer_args if x != "--"]
    ledger, out = LEDGER_DIR, Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = ledger_rows(ledger)
    if any(r["name"] == a.name and r.get("event") in ("start", "end") for r in rows):
        raise SystemExit(f"run name {a.name} already in ledger")  # refused attempts don't block a retry
    trainer = Path(a.trainer)
    env = dict(os.environ, PSF_LAUNCHER_DIR=str(HERE), OMP_NUM_THREADS="1")
    monitor_restarted = ensure_monitor()
    # 1. probe
    t0 = time.time()
    probe_path = out / "probe.json"
    pr = subprocess.run(["torchrun", "--standalone", "--nproc_per_node=1", trainer.name, *targs, f"--out-dir={out}",
                         f"--flop-probe={probe_path}"], cwd=trainer.parent, env=env, capture_output=True, text=True)
    (out / "probe.log").write_text(pr.stdout[-20000:] + "\n--- stderr ---\n" + pr.stderr[-20000:])
    if pr.returncode != 0 or not probe_path.exists():
        raise SystemExit(f"FLOP probe failed (rc={pr.returncode}); see {out / 'probe.log'}")
    plan = json.loads(probe_path.read_text())
    ftok = plan["probe"]["flops_per_token"]
    lineage = charged_of(rows, a.parent) if a.parent else 0.0
    planned = ftok * plan["tokens"] + lineage
    used = charged_total(rows)
    base = {"name": a.name, "parent": a.parent or None, "purpose": a.purpose, "out_dir": str(out), "nproc": a.nproc,
            "trainer_args": targs, "code_sha256": code_hash([trainer.parent, HERE]), "host": host_info(),
            "N": plan["N"], "N_total": plan["N_total"], "depth": plan.get("depth"), "total_batch_size": plan["total_batch_size"],
            "flops_per_token_measured": ftok, "flops_per_token_trainer_estimate": plan["flops_per_token_estimate"],
            "planned_tokens": plan["tokens"], "planned_flops": planned, "lineage_flops": lineage,
            "probe_non_aten_ops": plan["probe"]["non_aten_ops"], "probe_sec": round(time.time() - t0, 1),
            "loader_world_env": os.environ.get("PSF_LOADER_WORLD"), "monitor_restarted": monitor_restarted}
    if planned > a.cap_run * (1 + 1e-9):
        append(ledger, {**base, "event": "refused", "time": now(), "time_unix": round(time.time(), 1), "reason": f"planned {planned:.3e} > per-run cap {a.cap_run:.3e}"})
        raise SystemExit(f"refused: planned {planned:.3e} FLOPs > per-run cap {a.cap_run:.3e}")
    if used + planned - lineage > a.cap_total * (1 + 1e-9):
        append(ledger, {**base, "event": "refused", "time": now(), "time_unix": round(time.time(), 1), "reason": f"total {used:.3e} + {planned - lineage:.3e} > cap {a.cap_total:.3e}"})
        raise SystemExit(f"refused: total would exceed {a.cap_total:.3e}")
    data_dir = next((x.split("=", 1)[1] for x in targs if x.startswith("--data-dir=")), "/data/pool")
    man, nshards = data_manifest(data_dir)
    base.update({"data_dir": data_dir, "data_manifest_sha256": man, "data_shards": nshards,
                 "data_manifest_known": {POOL_V1_MANIFEST: "pool_v1", POOL_EXT_MANIFEST: "pool_v1+extension"}.get(man, "UNKNOWN")})
    append(ledger, {**base, "event": "start", "time": now(), "time_unix": round(time.time(), 1), "charged_before": used})
    # 3. run
    log = out / "train.log"
    t1 = time.time()
    with open(log, "w") as lf:
        proc = subprocess.Popen(["torchrun", "--standalone", f"--nproc_per_node={a.nproc}", trainer.name, *targs, f"--out-dir={out}"],
                                cwd=trainer.parent, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        killed = None
        while proc.poll() is None:
            time.sleep(10)
            spent = ftok * steps_logged(log) * plan["total_batch_size"] + lineage
            if spent > a.cap_run * (1 + 1e-9):
                killed = f"cap: {spent:.3e} > {a.cap_run:.3e}"
            elif a.max_sec and time.time() - t1 > a.max_sec:
                killed = f"wall clock > {a.max_sec:.0f}s"
            if killed:
                os.killpg(proc.pid, signal.SIGTERM); time.sleep(20)
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                break
        rc = proc.wait()
    # 4. charge
    steps = steps_logged(log)
    metrics = json.loads((out / "metrics.json").read_text()) if (out / "metrics.json").exists() else {}
    tokens = metrics.get("tokens") if (rc == 0 and metrics) else steps * plan["total_batch_size"]
    charged = ftok * tokens
    end = {**base, "event": "end", "time": now(), "time_unix": round(time.time(), 1), "rc": rc, "killed": killed, "steps_run": steps,
           "tokens_trained": tokens, "charged_flops": charged, "charged_total_after": used + charged,
           "wall_sec": round(time.time() - t1, 1), "train_time_sec": metrics.get("train_time_sec"),
           "final_dev_bpb": metrics.get("final_dev_bpb"), "peak_mem_mib": metrics.get("peak_mem_mib"),
           "status": "ok" if (rc == 0 and metrics.get("final_dev_bpb") is not None) else "failed"}
    if end["train_time_sec"]:
        gpu = (end["host"]["gpus"] or [""])[0]
        peak = 989e12  # dense BF16 peak, H100 SXM and H200 alike
        end["mfu_bf16"] = charged / end["train_time_sec"] / (a.nproc * peak)
    append(ledger, end)
    print(json.dumps({k: end[k] for k in ("name", "status", "rc", "N", "tokens_trained", "charged_flops",
                                         "charged_total_after", "final_dev_bpb", "wall_sec") if k in end}))
    return 0 if end["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
