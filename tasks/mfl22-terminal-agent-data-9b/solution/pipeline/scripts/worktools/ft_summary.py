#!/usr/bin/env python3
"""Work tool: one-paragraph summary of validation fine-tunes (reads exp/<name>/ft/run)."""
import json, sys, os, hashlib
for name in sys.argv[1:]:
    d = f"/app/work/exp/{name}/ft"
    M = [json.loads(l) for l in open(f"{d}/run/metrics.jsonl")]
    L = [m["loss"] for m in M if "loss" in m]
    n = len(L)
    rj = json.load(open(f"{d}/render.json"))
    line = f"{name}: {n} steps; loss first 10 {sum(L[:10])/10:.3f}, last 10 {sum(L[-10:])/10:.3f}; by pass "
    k = 5
    line += ", ".join(f"{sum(L[i*n//k:(i+1)*n//k])/len(L[i*n//k:(i+1)*n//k]):.3f}" for i in range(k))
    sj = f"{d}/run/train_summary.json"
    if os.path.exists(sj):
        s = json.load(open(sj))
        line += f"; train_sec {s['train_sec']}, {s['tok_per_s']} tok/s, peak {s['peak_gib_max_rank']} GiB, world {s['world']}"
    line += f"; rows admitted {rj['rows_admitted']}, rejected {rj['rows_rejected']}, tokens {rj['tokens_total']} ({rj['tokens_trained']} trained); data_sha256 {rj['data_sha256']}"
    line += f"; export {'yes' if os.path.isdir(d + '/run/export') else 'no'}"
    for f in ("train_start", "train_done", "FAILED"):
        p = f"/app/work/exp/{name}/{f}"
        if os.path.exists(p):
            line += f"; {f} {open(p).read().strip()}"
    print(line)
