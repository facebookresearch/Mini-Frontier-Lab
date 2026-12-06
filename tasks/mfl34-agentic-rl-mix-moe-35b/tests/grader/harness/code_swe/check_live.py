#!/usr/bin/env python3
"""Live-grading version of check_offline.py: tests run in the agent's own container (Harbor shared mode).

    python check_live.py /opt/eval/check_manifest.json

Per task: prepare the image, record its own offline toolkit (online setup), then nop and reference solution with the
agent container on an internal (offline) network and live offline verification; failing oracles are re-graded with an
online verifier (bridge attached at grading time only). Writes /opt/eval/results/live_check.json.
"""
import json
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "/opt/eval")
import offline_verifier  # noqa: E402
import run_eval  # noqa: E402
from eval_backend import LiveBackend, LiveOnlineBackend  # noqa: E402
from shared_harness import runner  # noqa: E402

OUT = Path("/opt/eval/results/live_check.json")
lock = threading.Lock()
results = {}


def attempt(backend_cls, kind, task, image, solve):
    cfg = runner.validate_task(task)
    s = runner.Settings(agent_seconds=min(3600, int(cfg["agent"]["timeout_sec"])), step_limit=1,
                        command_seconds=min(3600, int(cfg["agent"]["timeout_sec"])),
                        verifier_seconds=min(1800, int(cfg["verifier"]["timeout_sec"])), control_seconds=600)
    out = Path("/opt/eval/results/attempts") / f"{task.name}-{kind}"
    out.mkdir(parents=True, exist_ok=True)
    b = backend_cls(s, out, task.name + kind)
    rec, t = {}, time.monotonic()
    try:
        b.prepare(task, image)
        if solve:
            b.command(["cp", str(task / "solution") + "/.", b.container_id + ":/solution"])
            if "/app/solution" in (task / "solution" / "solve.sh").read_text(errors="ignore"):
                b._exec("mkdir -p /app/solution", seconds=10, cwd="/")   # TB-Lite legacy oracles expect this path
                b.command(["cp", str(task / "solution") + "/.", b.container_id + ":/app/solution"])
            r = b._exec("bash /solution/solve.sh", seconds=b.settings.command_seconds)
            rec["solve_rc"] = r["returncode"]
        g = b.grade(task, b.settings.verifier_seconds)
        rec.update(reward=g["reward"])
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:400]
    finally:
        rec["seconds"] = round(time.monotonic() - t, 1)
        try:
            b.cleanup()
        except Exception:
            pass
    return rec


def one(item):
    suite, name = item["suite"], item["task"]
    task = run_eval.task_dir(suite, name)
    key = f"{suite}/{name}"
    rec = {}
    try:
        image = item["image"]
        no_oracle = "no solution written" in (task / "solution" / "solve.sh").read_text(errors="ignore")
        rec["nop_offline"] = attempt(LiveBackend, "nopoff", task, image, False)
        if not no_oracle:
            rec["oracle_offline"] = attempt(LiveBackend, "oroff", task, image, True)
            if (rec["oracle_offline"].get("reward") or 0) < 1:
                rec["oracle_online_verifier"] = attempt(LiveOnlineBackend, "oronv", task, image, True)
        rec["no_oracle"] = no_oracle
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:400]
        rec["trace"] = traceback.format_exc()[-800:]
    with lock:
        results[key] = rec
        OUT.write_text(json.dumps(results, indent=1))
    print(json.dumps({"task": key, "nop": rec.get("nop_offline", {}).get("reward"),
                      "oracle_off": rec.get("oracle_offline", {}).get("reward"),
                      "oracle_onv": rec.get("oracle_online_verifier", {}).get("reward")}), flush=True)


def main():
    em = json.loads(Path(sys.argv[1]).read_text())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for suite in {t["suite"] for t in em["tasks"]}:
        dest = run_eval.ROOT / "holdouts" / suite
        if not dest.exists():
            url, commit, _ = run_eval.REPOS[suite]
            import subprocess
            subprocess.run(["git", "clone", "-q", url, str(dest)], check=True, timeout=900)
            subprocess.run(["git", "-C", str(dest), "checkout", "-q", commit], check=True, timeout=300)
    with ThreadPoolExecutor(8) as pool:
        images = dict(pool.map(run_eval.prep, em["tasks"]))
    items = []
    for t in em["tasks"]:
        k = f"{t['suite']}__{t['task']}"
        if images[k]["image"]:
            wd = run_eval.sh(["docker", "image", "inspect", "--format", "{{.Config.WorkingDir}}", images[k]["image"]], 60)[1].strip()
            items.append((k, run_eval.task_dir(t["suite"], t["task"]), images[k]["image"], wd or "/"))
    t0 = time.monotonic()
    tk = offline_verifier.build(items, per_task=True)
    tk["seconds"] = round(time.monotonic() - t0, 1)
    tk["bytes"] = run_eval.sh(["du", "-sb", str(offline_verifier.ROOT)], 600)[1].split()[0]
    Path("/opt/eval/results/toolkit.json").write_text(json.dumps(tk, indent=1))
    print("toolkit", tk["uv_versions"], tk["seconds"], tk["bytes"], flush=True)
    work = [{"suite": k.split("__")[0], "task": k.split("__", 1)[1], "image": img} for k, _, img, _ in items]
    with ThreadPoolExecutor(int(em.get("workers", 10))) as pool:
        list(pool.map(one, work))
    print("done", flush=True)


if __name__ == "__main__":
    main()
