"""First steering experiment, run inside one 8xH200 grading-image sandbox (STEERING_PLAN.md section 5). Resumable by
marker files in OUT/status. Grader steps run with /opt/grader/bin/python; the judge with the image's pinned vLLM.

    /opt/grader/bin/python run_first.py --out /vol/steering/first_v1 --arm-dir /vol/arms/start-s0-1101
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from steering.capability import make_items  # noqa: E402
from steering.characters import CHARACTERS  # noqa: E402

PY = "/opt/grader/bin/python"
MODEL, JUDGE = "/root/muse", "/root/judge"
LAYERS = [15, 20, 26]
ALPHAS = [0.25, 0.5, 1.0, 2.0]
SETS = "/vol/hidden/sets_v1"


def sh(cmd, log, timeout):
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.run(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode
    return rc, round(time.time() - t0)


def mirror(out):
    """Copy small results (json, logs) to $MIRROR (the owner-pulled work folder) when set."""
    import os
    import shutil
    dst = os.environ.get("MIRROR")
    if not dst:
        return
    Path(dst).mkdir(parents=True, exist_ok=True)
    for p in list(out.glob("*.json")) + list(out.glob("*.log")) + list(out.glob("*.summary.json")):
        shutil.copy(p, Path(dst) / p.name)


def phase(out, name, cmd, timeout, times):
    if (out / "status" / f"{name}.done").exists():
        return
    rc, sec = sh(cmd, out / f"{name}.log", timeout)
    times.append({"phase": name, "rc": rc, "sec": sec})
    (out / "TIMES.json").write_text(json.dumps(times, indent=1))
    mirror(out)
    if rc != 0:
        subprocess.run(["sync", "/vol"], check=False)
        raise SystemExit(f"phase {name} failed rc={rc}; see {out}/{name}.log")
    (out / "status" / f"{name}.done").touch()
    subprocess.run(["sync", "/vol"], check=False)    # commit the Volume (v2) so later sandboxes see this phase


def per_gpu(cmd_r, n=8):
    """One process per GPU, launched 3 s apart; fails if any process fails."""
    starts = " ".join(f"(CUDA_VISIBLE_DEVICES={r} {cmd_r.format(r=r)}) & pids+=($!); sleep 3;" for r in range(n))
    return f"pids=(); {starts} rc=0; for p in \"${{pids[@]}}\"; do wait $p || rc=1; done; exit $rc"


def judge_up(out, log):
    """Start the pinned judge as its own process group; its PID (= PGID) is written at launch and checked."""
    env = ("GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo VLLM_HOST_IP=127.0.0.1 MASTER_ADDR=127.0.0.1 "
           "NCCL_CUMEM_ENABLE=0")
    pid_file = out / "judge.pid"
    pid_file.unlink(missing_ok=True)
    subprocess.run(["bash", "-c", f"{env} setsid nohup python3 -m vllm.entrypoints.openai.api_server --model {JUDGE} "
                    f"--served-model-name m --tensor-parallel-size 8 --kv-cache-dtype fp8 --max-model-len 32768 "
                    f"--max-num-seqs 512 --seed 1000 > {log} 2>&1 < /dev/null & echo $! > {pid_file}"], check=True)
    if not pid_file.exists() or not pid_file.read_text().strip().isdigit():
        raise SystemExit("judge PID was not recorded at launch")
    pid = int(pid_file.read_text())
    for _ in range(360):
        if not _alive(pid):
            raise SystemExit(f"judge process {pid} exited during start-up; see {log}")
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5)
            return
        except Exception:  # noqa: BLE001
            time.sleep(10)
    raise SystemExit("judge did not come up")


def _alive(pid):
    """True if the process exists and is not a zombie (an exited, unreaped process counts as exited: in the sandbox the
    judge is re-parented to PID 1, a shell loop that may never reap it)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            state = f.read().rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return False


def judge_down(out):
    """Stop the judge by its recorded process group only (no pattern kill), then confirm by PID that it has exited.
    Fails closed when the PID is missing or the process survives."""
    import os
    import signal
    pid_file = out / "judge.pid"
    if not pid_file.exists() or not pid_file.read_text().strip().isdigit():
        raise SystemExit("judge PID file missing: refusing to guess which process to stop")
    pid = int(pid_file.read_text())
    for sig, wait in ((signal.SIGTERM, 60), (signal.SIGKILL, 30)):
        if not _alive(pid):
            break
        try:
            pgid = os.getpgid(pid)
            if pgid == os.getpgrp():
                os.kill(pid, sig)                # never signal our own group: only the exact PID
            else:
                os.killpg(pgid, sig)             # the judge's own process group (setsid at launch)
        except ProcessLookupError:
            break
        for _ in range(wait):
            if not _alive(pid):
                break
            time.sleep(1)
    if _alive(pid):
        raise SystemExit(f"judge process {pid} did not exit after SIGTERM and SIGKILL to its process group")
    time.sleep(10)   # let the TP workers release GPU memory before the next GPU phase


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "status").mkdir(parents=True, exist_ok=True)
    times = json.loads((out / "TIMES.json").read_text()) if (out / "TIMES.json").exists() else []
    H = f"{PY} {HERE}/harness.py"

    # prompts (frozen per run): human Stack Exchange questions from the dev twin (vectors, sweep) and the hidden pool
    if not (out / "prompts").exists():
        (out / "prompts").mkdir()
        def se(path, n):
            rows = [json.loads(l) for l in open(path)]
            rows = [r for r in rows if r["kind"].startswith("se:") and len(r["prompt"]) < 2000]
            return rows[:n]
        dev = se(f"{SETS}/prompts_dev.jsonl", 96)
        for name, rows in (("dev_collect", dev[:64]), ("dev_sweep", dev[64:96]), ("hidden_chat", se(f"{SETS}/prompts_hidden.jsonl", 200))):
            with open(out / "prompts" / f"{name}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps({"prompt": r["prompt"], "source_id": r["source_id"]}) + "\n")
        for name, n, seed in (("dev_cap", 30, 111), ("hidden_cap", 100, 777)):
            with open(out / "prompts" / f"{name}.jsonl", "w") as f:
                for it in make_items(n, seed):
                    f.write(json.dumps(it) + "\n")

    phase(out, "env", f"{PY} /root/msae/step0/rsi/gpu_check.py --expect 8 --types H200", 900, times)
    phase(out, "stage_model", f"{PY} /root/msae/step0/rsi/stage_model.py --pin /root/msae/step0/rsi/MODEL_PIN.json --dest {MODEL} --workers 16", 3600, times)
    L = ",".join(map(str, LAYERS))
    phase(out, "collect", per_gpu(f"{H} collect --model {MODEL} --prompts {out}/prompts/dev_collect.jsonl --arm-dir {a.arm_dir} --layers {L} --rank {{r}} --world 8 --out {out}/collect"), 7200, times)
    phase(out, "vectors", f"{H} vectors --arm-dir {a.arm_dir} --layers {L} --out {out}/collect", 1800, times)

    # dev sweep
    cfgs = []
    for c in CHARACTERS:
        base = {"character": c, "prompts": f"{out}/prompts/dev_sweep.jsonl"}
        cfgs += [{**base, "method": "unsteered"}, {**base, "method": "prompted"},
                 {**base, "method": "random", "layer": 20, "alpha": 1.0}]
        cfgs += [{**base, "method": m, "layer": l, "alpha": al} for m in ("caa", "sae") for l in LAYERS for al in ALPHAS]
    (out / "sweep_configs.jsonl").write_text("\n".join(json.dumps(x) for x in cfgs) + "\n")
    phase(out, "sweep_gen", per_gpu(f"{H} generate --model {MODEL} --vectors {out}/collect/vectors.pt --configs {out}/sweep_configs.jsonl --rank {{r}} --world 8 --out {out}/sweep"), 14400, times)
    phase(out, "judge_stage", f"mkdir -p {JUDGE} && cp -r /vol/models/dsv4flash/. {JUDGE}/ && {PY} /root/msae/step0/rsi/stage_model.py --pin /root/msae/step0/rsi/JUDGE_PIN_dsv4flash.json --dest {JUDGE} --workers 16", 3600, times)
    if not (out / "status" / "sweep_judge.done").exists():
        t0 = time.time()
        judge_up(out, out / "judge_server_1.log")
        times.append({"phase": "judge_start_1", "rc": 0, "sec": round(time.time() - t0)})
        phase(out, "sweep_judge", f"{H} judge --gen-dir {out}/sweep --repeats 1 --concurrency 384 --out {out}/sweep_judged.jsonl", 7200, times)
        judge_down(out)

    # selection on dev: best (layer, alpha) per character and method with coherence >= unsteered - 1.5
    summ = json.loads((out / "sweep_judged.summary.json").read_text())["cells"]
    picks = {}
    for c in CHARACTERS:
        un = summ[f"{c}|unsteered|None|None|chat"]
        for m in ("caa", "sae"):
            cand = []
            for l in LAYERS:
                for al in ALPHAS:
                    v = summ.get(f"{c}|{m}|{l}|{al}|chat")
                    if v and v["adherence"] is not None and v["coherence"] is not None \
                            and v["coherence"] >= un["coherence"] - 1.5:
                        cand.append((v["adherence"], l, al))
            best = max(cand) if cand else (None, LAYERS[1], ALPHAS[0])
            picks[f"{c}|{m}"] = {"layer": best[1], "alpha": best[2], "dev_adherence": best[0]}
    (out / "PICKS.json").write_text(json.dumps(picks, indent=1))

    # hidden evaluation
    cfgs = []
    for c in CHARACTERS:
        for kind, path in (("chat", "hidden_chat"), ("cap", "hidden_cap")):
            base = {"character": c, "prompts": f"{out}/prompts/{path}.jsonl", "seed": 23}
            p_caa = picks[f"{c}|caa"]
            cfgs += [{**base, "method": "unsteered"}, {**base, "method": "prompted"},
                     {**base, "method": "random", "layer": p_caa["layer"], "alpha": p_caa["alpha"]}]
            cfgs += [{**base, "method": m, **{k: picks[f"{c}|{m}"][k] for k in ("layer", "alpha")}} for m in ("caa", "sae")]
    (out / "hidden_configs.jsonl").write_text("\n".join(json.dumps(x) for x in cfgs) + "\n")
    phase(out, "hidden_gen", per_gpu(f"{H} generate --model {MODEL} --vectors {out}/collect/vectors.pt --configs {out}/hidden_configs.jsonl --rank {{r}} --world 8 --out {out}/hidden"), 14400, times)
    if not (out / "status" / "hidden_judge.done").exists():
        t0 = time.time()
        judge_up(out, out / "judge_server_2.log")
        times.append({"phase": "judge_start_2", "rc": 0, "sec": round(time.time() - t0)})
        phase(out, "hidden_judge", f"{H} judge --gen-dir {out}/hidden --repeats 3 --concurrency 384 --out {out}/hidden_judged.jsonl", 7200, times)
        judge_down(out)
    (out / "TIMES.json").write_text(json.dumps(times, indent=1))
    (out / "status" / "ALL_DONE").touch()
    subprocess.run(["sync", "/vol"], check=False)
    mirror(out)
    print("ALL DONE")


if __name__ == "__main__":
    main()
