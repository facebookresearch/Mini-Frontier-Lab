#!/usr/bin/env python3
"""Run the scaffold on task containers on this node (Docker: bash /opt/rsi/start_docker.sh).

    ROLLOUT_API_BASE=http://127.0.0.1:18765/v1 ROLLOUT_API_KEY=... python run_eval.py /opt/eval/eval_manifest.json

eval_manifest.json: {"model": {...shared-harness model identity...}, "seeds": [...], "settings": {...},
                     "tasks": [{"suite": "facet", "task": "<task id>"} | {"suite": "local", "task": "/path"}, ...], "workers": 16}
Steps: prepare each task's image (pull the task's docker_image, or build environment/ with network), run the shared
harness (agent offline; verifier per backend), and write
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

ROOT = Path(os.environ.get("EVAL_ROOT", "/app/work/eval"))       # results, toolkits
FACET_ROOT = Path(os.environ.get("FACET_ROOT", "/app/tasks/facet"))   # staged at node setup (5,976 cleared tasks)
REPOS = {}            # this copy runs only the FACET pool (and any Harbor-format task folders you add)
SHARED_TOOLKIT = set()


def sh(args, timeout):
    t = time.monotonic()
    p = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout)
    return p.returncode, (p.stdout + p.stderr)[-800:], round(time.monotonic() - t, 1)


def task_dir(suite, task):
    if suite == "facet":
        return FACET_ROOT / task
    if suite == "local":   # {"suite": "local", "task": "/abs/path/to/a/harbor/task"}
        return Path(task)
    raise ValueError(f"unknown suite {suite}")


def override_timeouts(d, agent, verifier):
    import re
    p = d / "task.toml"
    t = p.read_text()
    t = re.sub(r"(\[agent\][^\[]*?timeout_sec\s*=\s*)[0-9.]+", lambda m: m.group(1) + f"{float(agent)}", t, flags=re.S)
    t = re.sub(r"(\[verifier\][^\[]*?timeout_sec\s*=\s*)[0-9.]+", lambda m: m.group(1) + f"{float(verifier)}", t, flags=re.S)
    p.write_text(t)


def prep(item):
    suite, task = item["suite"], item["task"]
    d = task_dir(suite, task)
    env = tomllib.loads((d / "task.toml").read_text()).get("environment", {})
    if env.get("docker_image"):
        image = env["docker_image"]
        rc, tail, sec = sh(["docker", "pull", image], 1800)
        route = "pull"
    else:
        image = f"task-{suite}/{Path(task).name.lower()}:pinned"
        rc, tail, sec = sh(["docker", "build", "-t", image, str(d / "environment")], 1800)
        route = "build"
    return f"{suite}__{task}", {"image": image if rc == 0 else None, "route": route, "rc": rc, "seconds": sec,
                                "tail": tail if rc else ""}


def main():
    em = json.loads(Path(sys.argv[1]).read_text())
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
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
    with ThreadPoolExecutor(int(em.get("prep_workers", 8))) as pool:
        images = dict(pool.map(prep, em["tasks"]))
    (out / "images.json").write_text(json.dumps(images, indent=1))
    prep_sec = round(time.monotonic() - t0, 1)
    if em.get("backend") == "eval_backend:LiveBackend":   # record each task's offline test toolkit (setup, online)
        import offline_verifier
        items, shared = [], set()
        for t in em["tasks"]:
            k = f"{t['suite']}__{t['task']}"
            if t["suite"] in SHARED_TOOLKIT:   # record once, under the suite's shared key (eval_backend uses it)
                if t["suite"] in shared or not images[k]["image"]:
                    continue
                shared.add(t["suite"])
                k = f"{t['suite']}__shared"
                wd = sh(["docker", "image", "inspect", "--format", "{{.Config.WorkingDir}}", images[f"{t['suite']}__{t['task']}"]["image"]], 60)[1].strip()
                items.append((k, task_dir(t["suite"], t["task"]), images[f"{t['suite']}__{t['task']}"]["image"], wd or "/"))
                continue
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
    summary = {"runner_rc": rc, "image_prep_seconds": prep_sec, "run_seconds": run_sec,
               "image_failures": sorted(k for k, v in images.items() if not v["image"]), "per_suite": per}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
