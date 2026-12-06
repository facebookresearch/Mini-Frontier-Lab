#!/usr/bin/env python3
"""Sustained per-GPU throughput check: all 8 GPUs run bf16 8192^3 matmuls at once for --seconds; report TFLOPS,
SM clock and temperature per GPU. Exit 1 if any GPU is below --min-frac of the median (a throttled straggler slows
every rank of a data-parallel job; the allocation/NCCL check in gpu_check.py does not catch it)."""
import argparse, json, multiprocessing as mp, subprocess, sys, time

def burn(i, seconds, q):
    import torch
    torch.cuda.set_device(i)
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16); b = torch.randn_like(a)
    for _ in range(3): a @ b
    torch.cuda.synchronize(); n, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        for _ in range(10): a @ b
        torch.cuda.synchronize(); n += 10
    q.put((i, 2 * 8192 ** 3 * n / (time.time() - t0) / 1e12))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seconds", type=float, default=45); ap.add_argument("--min-frac", type=float, default=0.85)
    a = ap.parse_args(); mp.set_start_method("spawn"); q = mp.Queue()
    ps = [mp.Process(target=burn, args=(i, a.seconds, q)) for i in range(8)]
    [p.start() for p in ps]; time.sleep(a.seconds * 0.8)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=index,clocks.sm,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    [p.join() for p in ps]; tf = dict(q.get() for _ in ps)
    med = sorted(tf.values())[4]
    res = {"tflops": {k: round(v, 1) for k, v in sorted(tf.items())}, "median": round(med, 1), "smi_during": smi,
           "passed": all(v >= a.min_frac * med for v in tf.values()) and med > 500}
    print(json.dumps(res)); sys.exit(0 if res["passed"] else 1)
