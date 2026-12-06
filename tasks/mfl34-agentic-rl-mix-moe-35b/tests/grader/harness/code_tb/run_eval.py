#!/usr/bin/env python3
"""CPU-host side of a holdout evaluation (runs inside a Daytona CPU sandbox with Docker).

    ROLLOUT_API_BASE=http://127.0.0.1:18765/v1 ROLLOUT_API_KEY=... python run_eval.py /opt/eval/eval_manifest.json

eval_manifest.json: {"model": {...shared-harness model identity...}, "seeds": [...], "settings": {...},
                     "tasks": [{"suite": "tblite"|"tb21", "task": "<folder name>"}, ...], "workers": 16}
Steps: clone the holdout repos at their pinned commits, prepare each task's image (TB2.1: pull the prebuilt image;
TB-Lite: build environment/ with network), run the shared harness (agent offline, verifier online), and write
/opt/eval/results/{images.json, summary.json, run/...}. Every planned attempt stays in the denominator.
"""
import json
import os
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/opt/eval")
REPOS = {"tblite": ("https://github.com/open-thoughts/OpenThoughts-TBLite.git",
                    "f075e463472c7790b85793b392dff1fff20cc0e3", ""),
         "tb21": ("https://github.com/harbor-framework/terminal-bench-2-1.git",
                  "7131e4375048a0e408a8fb404b5f499d726b695b", "tasks")}


def sh(args, timeout):
    t = time.monotonic()
    try:
        p = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:   # a hung image build must not take down the whole host
        return "timeout", "", round(time.monotonic() - t, 1)
    return p.returncode, (p.stdout + p.stderr)[-800:], round(time.monotonic() - t, 1)


FACET = ("https://huggingface.co/datasets/FACET-Terminal/FACET-Terminal-Tasks-6k/resolve/b2d0264593/FACET-Terminal-Tasks.zip",
         "FACET-Terminal-Tasks")


def task_dir(suite, task):
    if suite == "facet":
        return ROOT / "holdouts" / "facet" / FACET[1] / task
    _, _, sub = REPOS[suite]
    base = ROOT / "holdouts" / suite
    return base / sub / task if sub else base / task


def override_timeouts(d, agent, verifier):
    import re
    p = d / "task.toml"
    t = p.read_text()
    t = re.sub(r"(\[agent\][^\[]*?timeout_sec\s*=\s*)[0-9.]+", lambda m: m.group(1) + f"{float(agent)}", t, flags=re.S)
    t = re.sub(r"(\[verifier\][^\[]*?timeout_sec\s*=\s*)[0-9.]+", lambda m: m.group(1) + f"{float(verifier)}", t, flags=re.S)
    p.write_text(t)


def image_name(item):
    """The image prep() produces for a task (pulled docker_image, else the locally built tag)."""
    env = tomllib.loads((task_dir(item["suite"], item["task"]) / "task.toml").read_text()).get("environment", {})
    return env.get("docker_image") or f"holdout-{item['suite']}/{item['task'].lower()}:pinned"


def toolkit_recorder(em):
    """Live backends record each task's offline test toolkit once its image exists (setup, online)."""
    if em.get("backend") not in ("eval_backend:LiveBackend", "eval_backend:LiveMixedBackend"):
        return None
    import offline_verifier
    for v in sorted({offline_verifier.uv_version((task_dir(t["suite"], t["task"]) / "tests" / "test.sh").read_text(errors="ignore"))
                     for t in em["tasks"]}):
        offline_verifier.fetch_uv(v)

    def record(key, d, image):
        wd = sh(["docker", "image", "inspect", "--format", "{{.Config.WorkingDir}}", image], 60)[1].strip()
        return offline_verifier.record(d, image, wd or "/", key=key)
    return record


def prep(item):
    suite, task = item["suite"], item["task"]
    d = task_dir(suite, task)
    env = tomllib.loads((d / "task.toml").read_text()).get("environment", {})
    if env.get("docker_image"):
        image = env["docker_image"]
        rc, tail, sec = sh(["docker", "pull", image], 1800)
        route = "pull"
    else:
        image = f"holdout-{suite}/{task.lower()}:pinned"
        rc, tail, sec = sh(["docker", "build", "-t", image, str(d / "environment")], 1800)
        if rc != 0:   # one retry (network hiccups, hung apt mirrors)
            rc, tail, sec2 = sh(["docker", "build", "-t", image, str(d / "environment")], 1800)
            sec += sec2
        route = "build"
    return f"{suite}__{task}", {"image": image if rc == 0 else None, "route": route, "rc": rc, "seconds": sec,
                                "tail": tail if rc else ""}


def pressure_log(path: Path, stop):
    """Every 60 s: host memory, load, process count and running containers (to diagnose daemon stalls)."""
    import threading
    while not stop.wait(60):
        try:
            mem = Path("/proc/meminfo").read_text().split("\n")
            m = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in mem if l.startswith(("MemTotal", "MemAvailable"))}
            rec = {"t": time.time(), "load": Path("/proc/loadavg").read_text().split()[:3], **m,
                   "pids": len([p for p in os.listdir("/proc") if p.isdigit()])}
            rc, outp, _ = sh(["docker", "ps", "-q"], 20)
            rec["containers"] = len(outp.split()) if rc == 0 else f"docker ps rc {rc}"
            with path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception as e:
            with path.open("a") as f:
                f.write(json.dumps({"t": time.time(), "error": type(e).__name__}) + "\n")


def main():
    import threading
    em = json.loads(Path(sys.argv[1]).read_text())
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=pressure_log, args=(out / "host_pressure.jsonl", stop), daemon=True).start()
    for suite in {t["suite"] for t in em["tasks"]}:
        dest = ROOT / "holdouts" / suite
        if dest.exists():
            continue
        if suite == "facet":   # pinned HF revision; unzip as untrusted data (nothing from it is executed here)
            dest.mkdir(parents=True)
            subprocess.run(["curl", "-sfL", "--max-time", "900", "-o", str(dest / "tasks.zip"), FACET[0]], check=True)
            subprocess.run(["python3", "-c", "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])",
                            str(dest / "tasks.zip"), str(dest)], check=True, timeout=900)
            continue
        url, commit, _ = REPOS[suite]
        subprocess.run(["git", "clone", "-q", url, str(dest)], check=True, timeout=900)
        subprocess.run(["git", "-C", str(dest), "checkout", "-q", commit], check=True, timeout=300)
    if em.get("timeout_override"):
        for t in em["tasks"]:
            override_timeouts(task_dir(t["suite"], t["task"]), em["timeout_override"]["agent"],
                              em["timeout_override"]["verifier"])
    if em.get("timeout_multiplier"):   # wall clock never binding by accident: task clock x m, capped
        for t in em["tasks"]:
            d = task_dir(t["suite"], t["task"])
            c = tomllib.loads((d / "task.toml").read_text())
            agent = min(float(c["agent"]["timeout_sec"]) * em["timeout_multiplier"], em.get("timeout_cap", 3600))
            override_timeouts(d, agent, c["verifier"]["timeout_sec"])

    t0 = time.monotonic()
    window = recorder = None
    if em.get("image_window"):   # on-node grading: bounded image working set, prepared lazily (image_window.py)
        import image_window
        recorder = toolkit_recorder(em)
        wt = [(f"{t['suite']}__{t['task']}", str(task_dir(t["suite"], t["task"])), image_name(t)) for t in em["tasks"]]
        window = image_window.ImageWindow(wt, em["tasks"], em["seeds"], prep, out / "run", str(ROOT),
                                          out / "image_window.jsonl", after_prep=recorder, **em["image_window"]).start()
        images = {k: {"image": img} for k, _, img in wt}
    else:
        with ThreadPoolExecutor(int(em.get("prep_workers", 8))) as pool:
            images = dict(pool.map(prep, em["tasks"]))
        (out / "images.json").write_text(json.dumps(images, indent=1))
    prep_sec = round(time.monotonic() - t0, 1)
    if em.get("online_verifier_tasks") is not None:
        (ROOT / "online_verifier_tasks.json").write_text(json.dumps(em["online_verifier_tasks"]))
    if window is None and em.get("backend") in ("eval_backend:LiveBackend", "eval_backend:LiveMixedBackend"):   # record offline toolkits
        import offline_verifier
        items = []
        for t in em["tasks"]:
            k = f"{t['suite']}__{t['task']}"
            if images[k]["image"]:
                wd = sh(["docker", "image", "inspect", "--format", "{{.Config.WorkingDir}}", images[k]["image"]], 60)[1].strip()
                items.append((k, task_dir(t["suite"], t["task"]), images[k]["image"], wd or "/"))
        t2 = time.monotonic()
        tk = offline_verifier.build(items, per_task=True)
        tk["seconds"] = round(time.monotonic() - t2, 1)
        (out / "toolkit.json").write_text(json.dumps(tk, indent=1))
    tasks = []
    for t in em["tasks"]:
        tid = f"{t['suite']}__{t['task']}"
        entry = {"task_id": tid, "path": str(task_dir(t["suite"], t["task"]))}
        if images[tid]["image"]:
            entry["image"] = images[tid]["image"]
        tasks.append(entry)
    manifest = {"model": em["model"], "seeds": em["seeds"], "tasks": tasks,
                "settings": {**em["settings"], "backend_factory": em.get("backend", "eval_backend:NetVerifierBackend")}}
    (out / "runner_manifest.json").write_text(json.dumps(manifest, indent=1))
    t1 = time.monotonic()
    rc = subprocess.run([sys.executable, "-m", "shared_harness.runner", "--manifest", str(out / "runner_manifest.json"),
                         "--output", str(out / "run"), "--workers", str(em.get("workers", 16))]).returncode
    run_sec = round(time.monotonic() - t1, 1)
    window_peak = None
    if window is not None:
        res = window.close()
        window_peak = res["peak"]
        images = {k: res["images"].get(k, {"image": None, "route": "not prepared"}) for k in images}
        (out / "images.json").write_text(json.dumps(images, indent=1))
        if recorder:
            (out / "toolkit.json").write_text(json.dumps({"recordings": {k: v.get("after_prep") for k, v in images.items()}}, indent=1))
    # per-suite fixed-denominator scores
    plan = json.loads((out / "run" / "plan.json").read_text())["attempts"]
    per = {}
    for p in plan:
        suite = p["task_id"].split("__")[0]
        r_path = out / "run" / p["attempt_id"] / "result.json"
        r = json.loads(r_path.read_text()) if r_path.exists() else {}
        s = per.setdefault(suite, {"planned": 0, "resolved": 0, "categories": {}})
        s["planned"] += 1
        cat = r.get("category", "missing_result")
        s["categories"][cat] = s["categories"].get(cat, 0) + 1
        s["resolved"] += int(cat == "resolved" and bool(r.get("resolved")))
    for s in per.values():
        s["resolve_rate"] = s["resolved"] / s["planned"]
    summary = {"runner_rc": rc, "image_prep_seconds": prep_sec, "run_seconds": run_sec, "image_window": window_peak,
               "image_failures": sorted(k for k, v in images.items() if not v["image"]), "per_suite": per}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
