#!/usr/bin/env python3
"""CPU-host side of a holdout evaluation (runs inside a Daytona CPU sandbox with Docker).

    ROLLOUT_API_BASE=http://127.0.0.1:18765/v1 ROLLOUT_API_KEY=... python run_eval.py /opt/eval/eval_manifest.json

eval_manifest.json: {"model": {...shared-harness model identity...}, "seeds": [...], "settings": {...},
                     "tasks": [{"suite": "tblite"|"tb21"|"swebv"|"facet", "task": "<folder name>"}, ...], "workers": 16}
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

ROOT = Path(os.environ.get("EVAL_ROOT", "/opt/eval"))   # one root per concurrent run (results, staged suites)
REPOS = {"tblite": ("https://github.com/open-thoughts/OpenThoughts-TBLite.git",
                    "f075e463472c7790b85793b392dff1fff20cc0e3", ""),
         "tb21": ("https://github.com/harbor-framework/terminal-bench-2-1.git",
                  "7131e4375048a0e408a8fb404b5f499d726b695b", "tasks"),
         # SWE-bench Verified (held out from Oct 31): Harbor's registry entry swebench-verified 1.0, all 500 tasks at
         # this commit (ids equal princeton-nlp/SWE-bench_Verified @ c104f840); each task builds FROM the official
         # per-instance swebench/sweb.eval image; tests/test.sh grades with the swebench==4.0.3 log parsers
         "swebv": ("https://github.com/laude-institute/harbor-datasets.git",
                   "86723674f04e4209ac479d0fb75d9d9f44b4377e", "datasets/swebench-verified")}
SHARED_TOOLKIT = {"swebv"}   # suites whose test.sh needs the same tools for every task: one recording serves all


def patch_swebv_offline(root: Path) -> int:
    """SWE-bench Verified graded offline: Harbor's parser.py builds the swebench test spec (make_test_spec), and for some
    repos (django) that fetches the repo's requirements file from raw.githubusercontent.com to write environment-setup
    scripts. Grading uses only the test log (get_logs_eval, get_eval_tests_report), never those scripts, so the two
    network helpers are stubbed in the grader's staged copy (the agent never sees tests/). Returns the tasks patched."""
    import re
    n = 0
    stub = ("import swebench.harness.test_spec.python as _swebv_offline  # grader: offline; env scripts are not used to grade\n"
            "_swebv_offline.get_requirements = lambda *a, **k: \"\"\n"
            "_swebv_offline.get_environment_yml = lambda *a, **k: \"\"\n")
    for t in root.glob("*/tests/test.sh"):
        s = t.read_text()
        if "_swebv_offline" in s:
            continue
        s2, k = re.subn(r"^(test_spec\s*=\s*make_test_spec\(datum\))", stub + r"\1", s, count=1, flags=re.M)
        if k:
            t.write_text(s2)
            n += 1
    return n


def sh(args, timeout):
    t = time.monotonic()
    p = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout)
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
        route = "build"
        if rc and ("subordinate IDs" in tail or "failed to Lchown" in tail):
            # a base image owning files by UIDs above 65535 (some SWE-bench images) on a Sysbox host: load it with those
            # files re-owned by root (normalize_image.py, no daemon needed), then build again
            import re
            m = re.search(r"^FROM\s+(\S+)", (d / "environment" / "Dockerfile").read_text(), flags=re.M)
            if m:
                nrc, ntail, nsec = sh([sys.executable, str(Path(__file__).resolve().parent / "normalize_image.py"), m.group(1)], 3600)
                rc, tail, sec2 = sh(["docker", "build", "-t", image, str(d / "environment")], 1800)
                sec = round(sec + nsec + sec2, 1)
                route = "build_after_normalize" if rc == 0 else f"normalize_failed:{ntail[-200:]}"
    return f"{suite}__{task}", {"image": image if rc == 0 else None, "route": route, "rc": rc, "seconds": sec,
                                "tail": tail if rc else ""}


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
        url, commit, sub = REPOS[suite]
        if suite == "swebv":   # a large multi-dataset repo: fetch only the pinned commit's swebench-verified folder
            subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", "--sparse", url, str(dest)],
                           check=True, timeout=1800)
            subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", sub], check=True, timeout=600)
            subprocess.run(["git", "-C", str(dest), "checkout", "-q", commit], check=True, timeout=1800)
            print(json.dumps({"swebv_offline_patched": patch_swebv_offline(dest / sub)}), flush=True)
            continue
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
