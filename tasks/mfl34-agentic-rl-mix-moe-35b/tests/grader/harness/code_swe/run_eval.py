# Feasibility copy: generic uploaded suites (task_dir / clone skip).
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
import shutil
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
    p = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout)
    return p.returncode, (p.stdout + p.stderr)[-800:], round(time.monotonic() - t, 1)


FACET = ("https://huggingface.co/datasets/FACET-Terminal/FACET-Terminal-Tasks-6k/resolve/b2d0264593/FACET-Terminal-Tasks.zip",
         "FACET-Terminal-Tasks")


def task_dir(suite, task):
    if suite == "facet":
        return ROOT / "holdouts" / "facet" / FACET[1] / task
    if suite not in REPOS:   # feasibility: hash-pinned task folders uploaded by the owner (--task-bundle)
        return ROOT / "holdouts" / suite / task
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
        # Registries rate-limit anonymous pulls (public ECR answered "toomanyrequests: Rate exceeded" to 8 parallel pulls
        # per host on Oct 29): retry with jittered backoff; the attempt count and wait go into images.json.
        import random
        sec, waited = 0.0, 0.0
        for attempt in range(12):
            rc, tail, s = sh(["docker", "pull", image], 1800)
            sec += s
            if rc == 0 or ("toomanyrequests" not in tail and "Rate exceeded" not in tail and attempt >= 2):
                break
            w = min(120, 10 * 2 ** min(attempt, 4)) + random.uniform(0, 10)
            time.sleep(w)
            waited += w
        route = f"pull (attempts {attempt + 1}, waited {round(waited)} s)"
    else:
        image = f"holdout-{suite}/{task.lower()}:pinned"
        flat = None
        if (d / "environment" / "flatten_base.json").exists():   # swev panel: high-UID base layers (swev_grader.py)
            import swev_grader
            try:
                flat = swev_grader.flatten_base(json.loads((d / "environment" / "flatten_base.json").read_text()))
            except Exception as e:
                flat = {"error": f"{type(e).__name__}: {e}"[:300]}
        import uv_vendor   # the uv install line reads vendored release files instead of GitHub (uv_vendor.py)
        ctx, note = uv_vendor.build_context(d / "environment", ROOT / "tmp" / "build-contexts")
        try:
            rc, tail, sec = sh(["docker", "build", "-t", image, str(ctx)], 1800)
        finally:
            if ctx != d / "environment":
                shutil.rmtree(ctx, ignore_errors=True)
        route = "build" if flat is None else f"build on flattened base ({json.dumps(flat)[:200]})"
        route += f"; {note}" if note else ""
    out = {"image": image if rc == 0 else None, "route": route, "rc": rc, "seconds": sec, "tail": tail if rc else ""}
    cfg = tomllib.loads((d / "task.toml").read_text())
    if rc == 0 and cfg.get("verifier", {}).get("environment_mode") == "separate":
        # Harbor separate verifier: its own image from tests/Dockerfile, built here with network (setup, not grading)
        vimage = f"holdout-{suite}/{task.lower()}-verifier:pinned"
        vrc, vtail, vsec = sh(["docker", "build", "-t", vimage, str(d / "tests")], 1800)
        out.update(verifier_image=vimage if vrc == 0 else None, verifier_rc=vrc, verifier_seconds=vsec,
                   verifier_tail=vtail if vrc else "")
        if vrc:
            out["image"] = None   # ungradable: counted as an image failure (attempts stay in the denominator)
    return f"{suite}__{task}", out


def main():
    em = json.loads(Path(sys.argv[1]).read_text())
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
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
        if suite not in REPOS:
            raise SystemExit(f"suite {suite}: task bundle missing under {dest}")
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

    if em.get("swev_grader_lock"):   # offline SWE-bench parser toolkit, built once at setup (network allowed here)
        import swev_grader
        (out / "swev_grader.json").write_text(json.dumps(swev_grader.build_toolkit(ROOT / em["swev_grader_lock"])))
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
    if window is None and em.get("backend") == "eval_backend:LiveBackend":   # record each task's offline test toolkit (setup, online)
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
