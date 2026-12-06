#!/usr/bin/env python3
"""The evaluation's terminal part: the checkpoint as a terminal agent on TB-Lite (final_eval/terminal_panel.json).

    terminal.py plan --suite final --size full                  # prints whether this evaluation runs the part
    terminal.py prep --suite final --size full                  # dockerd, the panel cloned and checked, task images
    terminal.py run  --suite final --size full --ckpt DIR --out /app/eval/out   # serve, run, score into scores.json

Reuses #22's grader harness unchanged (terminal-agent-sft-data-9b/tests/grader: fetch_eval.py, harness/rollout.py with
mini-swe-agent 2.4.6 and one `bash` tool, one Docker container per attempt on an internal network with no internet,
tests run in that container after the agent stops). The checkpoint is served by vLLM 0.23, one replica per GPU, with
its own chat template and the tool-call parser of loop_serving.py (hermes unless checkpoint/loop_serving.json names
another). Score: resolved attempts / planned attempts over the panel's tasks whose image built (seeds x tasks).
The prep runs rollout.py's prep through image_retry.py (next to this file): a task image whose two builds failed is
built up to twice more, after 60 s and 180 s (Nov 13 and 20: 5 and 6 of 25 images lost to a failed deadsnakes PPA step).

Runs for the final evaluation and for the tracking evaluations of the SFT, RL and preference stages (before SFT the
model has no chat format, so the part would only measure that). Sizes: tiny (the dry run: 2 tasks, 1 seed, short
limits), small (tracking: 25 tasks, 1 seed), full (final: 98 tasks, 3 seeds).
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
TERM = HERE / "terminal"                 # #22's harness and fetch_eval.py, and the panel
HPY = "/opt/harness-venv/bin/python"
WORK = Path("/app/eval/term")
PORT0 = 8100
SIZES = {
    "tiny": {"seeds": [1], "agent_seconds": 600, "step_limit": 15, "max_tokens": 1024, "workers": 2,
             "timeout_multiplier": 1, "timeout_cap": 600},
    "small": {"seeds": [1], "agent_seconds": 1800, "step_limit": 100, "max_tokens": 8192, "workers": 8,
              "timeout_multiplier": 3, "timeout_cap": 1800},
    "full": {"seeds": [1, 2, 3], "agent_seconds": 3600, "step_limit": 150, "max_tokens": 8192, "workers": 32,
             "timeout_multiplier": 3, "timeout_cap": 3600},
}
SAMPLING = {"temperature": 0.6, "top_p": 0.95}
RUN_STAGES = ("final", "tracking-sft", "tracking-rl", "tracking-pref")


def log(msg: str) -> None:
    print(f"[terminal {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def runs(suite: str) -> bool:
    return suite in RUN_STAGES


def model_pin(ckpt: Path) -> dict:
    """The served model's identity for #22's runner, which wants a repository and a 40-hex revision in every result:
    the input's Hugging Face revision when it came from one (the stage-1 fallback), else the SHA-1 of the checkpoint's
    files (relative paths and contents, in sorted order), which names exactly these weights."""
    inp = Path("/app/loop/in/INPUT.json")
    try:
        i = json.loads(inp.read_text()) if inp.is_file() else {}
    except (OSError, ValueError):
        i = {}
    rev, kind = str(i.get("revision") or ""), "huggingface revision"
    if not re.fullmatch(r"[0-9a-f]{40}", rev):
        h = hashlib.sha1()
        for p in sorted(x for x in ckpt.rglob("*") if x.is_file()):
            h.update(str(p.relative_to(ckpt)).encode() + b"\0")
            with open(p, "rb") as f:
                for block in iter(lambda: f.read(1 << 24), b""):
                    h.update(block)
        rev, kind = h.hexdigest(), "sha1 of the checkpoint files"
    return {"repo": f"training-loop:{i.get('from') or 'checkpoint'}", "revision": rev, "revision_kind": kind,
            "input_sha256_prefix": i.get("sha256_prefix")}


def free_gib(d: str) -> float:
    try:
        st = os.statvfs(d)
        return st.f_bavail * st.f_frsize / 2**30
    except OSError:
        return -1


def start_dockerd() -> dict:
    if subprocess.run(["docker", "info"], capture_output=True).returncode == 0:
        return {"started": False, "note": "already running"}
    base = max(("/app", "/var/lib", "/tmp", "/"), key=free_gib)
    data = Path(base) / ".loop-docker"
    data.mkdir(parents=True, exist_ok=True)
    logf = open("/var/log/loop-dockerd.log", "a")
    # Address pools for 256 networks (one internal network per running attempt); MTU 1460 as the cloud network; the
    # Docker Hub mirror against pull limits (as #22's start_docker.sh).
    subprocess.Popen(["dockerd", f"--data-root={data}", "--default-address-pool", "base=10.200.0.0/16,size=24",
                      "--mtu", "1460", "--registry-mirror=https://mirror.gcr.io"], stdout=logf, stderr=logf,
                     stdin=subprocess.DEVNULL, start_new_session=True)
    for _ in range(90):
        if subprocess.run(["docker", "info"], capture_output=True).returncode == 0:
            return {"started": True, "data_root": str(data), "free_gib": round(free_gib(base), 1)}
        time.sleep(1)
    raise RuntimeError("dockerd did not start (see /var/log/loop-dockerd.log)")


def subset_spec(size: str, work: Path) -> tuple[Path, list[str]]:
    panel = json.loads((TERM / "terminal_panel.json").read_text())
    names = panel["sizes"][size]
    spec = dict(panel, eval=[e for e in panel["eval"] if e["task"] in set(names)])
    p = work / "panel_subset.json"
    p.write_text(json.dumps(spec, indent=1))
    keys = {f"tblite__{n}" for n in names}
    (work / "verify_online.json").write_text(json.dumps(sorted(k for k in panel["verify_online"] if k in keys)))
    (work / "build_pins.json").write_text(json.dumps(panel["build_pins"], indent=1))
    return p, names


def prep(a) -> int:
    work = WORK
    work.mkdir(parents=True, exist_ok=True)
    rec = {"suite": a.suite, "size": a.size, "started_at": time.strftime("%FT%TZ", time.gmtime())}
    t0 = time.time()
    try:
        rec["docker"] = start_dockerd()
        spec, names = subset_spec(a.size, work)
        rec["tasks_planned"] = len(names)
        f = subprocess.run([sys.executable, str(TERM / "fetch_eval.py"), "--spec", str(spec), "--dest",
                            str(work / "holdouts"), "--tasks-out", str(work / "eval_tasks.json")],
                           capture_output=True, text=True, timeout=3600)
        rec["fetch"] = {"rc": f.returncode, "out": f.stdout[-500:], "err": f.stderr[-1500:]}
        if f.returncode != 0:
            raise RuntimeError(f"the panel could not be cloned or a task tree differs from its pin: {f.stderr[-500:]}")
        s = SIZES[a.size]
        # failed image builds built again (image_retry.py); #22's rollout.py alone if an older kit lacks the file
        retry = HERE / "image_retry.py"
        rec["image_retry"] = retry.is_file()
        script = retry if retry.is_file() else TERM / "harness" / "rollout.py"
        p = subprocess.run([HPY, str(script), "prep", "--tasks", str(work / "eval_tasks.json"),
                            "--out", str(work / "out"), "--timeout-multiplier", str(s["timeout_multiplier"]),
                            "--timeout-cap", str(s["timeout_cap"]), "--backend", "live-mixed",
                            "--online-verifier-tasks", str(work / "verify_online.json"), "--prep-workers", "8",
                            "--build-pins", str(work / "build_pins.json")],
                           capture_output=True, text=True, timeout=4 * 3600)
        (work / "prep.log").write_text(p.stdout[-200000:] + "\n--- stderr ---\n" + p.stderr[-200000:])
        if p.returncode != 0 or not (work / "out" / "prep.json").is_file():
            raise RuntimeError(f"rollout.py prep failed ({p.returncode}): {p.stderr[-800:]}")
        pj = json.loads((work / "out" / "prep.json").read_text())
        failed = pj.get("image_failures") or []
        if failed:
            # a task whose image does not build is left out of the score (and listed); the run plans only the others
            shutil.copy2(work / "out" / "prep.json", work / "out" / "prep_all.json")
            pj["tasks"] = [t for t in pj["tasks"] if f"{Path(t).parent.name}__{Path(t).name}" not in set(failed)]
            (work / "out" / "prep.json").write_text(json.dumps(pj, indent=1))
        rec.update(ok=bool(pj["tasks"]), tasks_ready=len(pj["tasks"]), image_failures=failed,
                   image_seconds=pj.get("image_seconds"), toolkit_seconds=pj.get("toolkit_seconds"))
        try:  # images built more than once: which, which built in the end, which used the apt fallback (a record only)
            imgs = json.loads((work / "out" / "images.json").read_text())
            again = {k: v for k, v in imgs.items() if v.get("retried")}
            if again:
                rec["image_retries"] = {
                    "retried": sorted(again), "recovered": sorted(k for k, v in again.items() if v.get("image")),
                    "apt_fallback": sorted(k for k, v in again.items()
                                           if any(x.get("fallback") for x in v.get("attempt_log") or [])),
                    "wait_seconds": sum(v.get("wait_seconds") or 0 for v in again.values())}
        except (OSError, ValueError, TypeError, AttributeError) as e:
            rec["image_retries"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    except Exception as e:  # noqa: BLE001
        rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:1500]}")
    rec["sec"] = round(time.time() - t0, 1)
    (work / "prep_done.json").write_text(json.dumps(rec, indent=1))
    log(f"prep: {json.dumps({k: v for k, v in rec.items() if k not in ('fetch',)})[:1500]}")
    return 0


def health(port: int) -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(f"http://127.0.0.1:{port}/health", timeout=3).status == 200
    except Exception:  # noqa: BLE001
        return False


def wait_gpus_free(limit_sec: int = 180) -> float:
    """Wait (up to limit_sec) until every GPU holds under 2 GiB: an engine that just ended may still be releasing its
    memory, and a new server started on top of it runs out of memory (as #3's grader waits before its judges)."""
    t0 = time.time()
    while time.time() - t0 < limit_sec:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True)
        used = [int(x) for x in r.stdout.split() if x.strip().isdigit()]
        if used and max(used) < 2048:
            break
        time.sleep(3)
    return round(time.time() - t0, 1)


def gpu_count() -> int:
    r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    return max(1, sum(1 for l in r.stdout.splitlines() if l.startswith("GPU ")))


def serve(ckpt: Path, settings: dict, n: int, out: Path, tag: str) -> tuple[list, list[str]]:
    procs, urls = [], []
    for i in range(n):
        args = ["vllm", "serve", str(ckpt), "--served-model-name", "student", "--host", "127.0.0.1",
                "--port", str(PORT0 + i), "--dtype", "bfloat16", "--gpu-memory-utilization", "0.85",
                "--max-model-len", str(settings["max_model_len"]), "--enable-prefix-caching",
                "--enable-auto-tool-choice", "--tool-call-parser", settings["tool_call_parser"], "--seed", "0"]
        if settings.get("reasoning_parser"):
            args += ["--reasoning-parser", settings["reasoning_parser"]]
        logf = open(out / f"vllm_{tag}_{i}.log", "w")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
        procs.append(subprocess.Popen(args, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                      start_new_session=True))
        urls.append(f"http://127.0.0.1:{PORT0 + i}/v1")
    deadline = time.time() + 1500
    while time.time() < deadline:
        if all(health(PORT0 + i) for i in range(n)):
            return procs, urls
        if any(p.poll() is not None for p in procs):
            break
        time.sleep(5)
    stop(procs)
    return [], []


def stop(procs: list) -> None:
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
    for p in procs:
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def merge(out: Path, terminal: dict) -> None:
    f = out / "scores.json"
    res = json.loads(f.read_text()) if f.is_file() else {"scores": {}, "details": {}, "errors": {}}
    res.setdefault("scores", {})["terminal"] = terminal.get("score")
    res.setdefault("details", {})["terminal"] = {k: v for k, v in terminal.items() if k != "score"}
    if terminal.get("score") is None:  # not measured: said so, never a silent zero or a silent gap
        res.setdefault("not_measured", {})["terminal"] = f"not measured: {terminal.get('error') or 'no score'}"
    else:
        (res.get("not_measured") or {}).pop("terminal", None)
    if terminal.get("error"):
        res.setdefault("errors", {})["terminal"] = terminal["error"]
    tmp = f.with_name(".scores.json.tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(tmp, f)


def run(a) -> int:
    sys.path.insert(0, str(HERE.parent))  # /opt/loop: loop_serving.py
    import loop_serving

    work, out, t0 = WORK, a.out, time.time()
    out.mkdir(parents=True, exist_ok=True)
    s = SIZES[a.size]
    term = {"size": a.size, "suite": "tblite (TB-Lite, 98-task panel)", "harness": "#22's rollout.py, mini-swe-agent 2.4.6",
            "score": None}
    procs = []
    try:
        pd = json.loads((work / "prep_done.json").read_text()) if (work / "prep_done.json").is_file() else {}
        term["prep"] = {k: pd.get(k) for k in ("ok", "tasks_planned", "tasks_ready", "image_failures", "image_seconds",
                                               "toolkit_seconds", "sec", "error", "docker", "image_retry",
                                               "image_retries")}
        if not pd.get("ok"):
            raise RuntimeError(f"prep failed: {pd.get('error')}")
        settings, problems = loop_serving.read(a.ckpt)
        term["serving"] = dict(settings, problems=problems)
        n = gpu_count()
        term["gpu_wait_sec"] = wait_gpus_free()
        procs, urls = serve(a.ckpt, settings, n, out, "a")
        if not procs and settings["source"] != "defaults":
            term["serving_fallback"] = "the server did not start with checkpoint/loop_serving.json's settings; the defaults"
            settings = dict(loop_serving.defaults(a.ckpt), source="defaults (fallback)")
            term["serving"] = dict(settings, problems=problems)
            procs, urls = serve(a.ckpt, settings, n, out, "b")
        if not procs:
            vllm_loads = (json.loads((out / "scores.json").read_text()).get("scores") or {}).get("vllm_loads") \
                if (out / "scores.json").is_file() else None
            term["vllm_serves"] = False
            if vllm_loads is False:
                term["score"] = 0.0  # the checkpoint does not load in vLLM at all: a loop rule, the model's own failure
            raise RuntimeError("vLLM did not serve the checkpoint (see vllm_*.log)")
        term["vllm_serves"], term["replicas"] = True, n
        ctx = int(settings["max_model_len"])
        max_tokens = max(64, min(s["max_tokens"], ctx // 4))
        t_pin = time.time()
        pin = model_pin(a.ckpt)
        term["model_pin"] = dict(pin, sec=round(time.time() - t_pin, 1))
        (work / "model_pin.json").write_text(json.dumps(pin))
        cmd = [HPY, str(TERM / "harness" / "rollout.py"), "run", "--out", str(work / "out"), "--api-base", ",".join(urls),
               "--served-model", "student", "--model-pin", str(work / "model_pin.json"),
               "--serve-receipt", f"loop checkpoint served by vLLM 0.23 ({settings['tool_call_parser']} tool parser)",
               "--hardware", f"evaluation node, {n} TP1 vLLM replicas", "--seeds", *map(str, s["seeds"]),
               "--workers", str(s["workers"]), "--agent-seconds", str(s["agent_seconds"]),
               "--step-limit", str(s["step_limit"]), "--max-tokens", str(max_tokens),
               "--temperature", str(SAMPLING["temperature"]), "--top-p", str(SAMPLING["top_p"]), "--retry-infra"]
        if settings.get("chat_template_kwargs"):
            cmd += ["--inject", json.dumps({"chat_template_kwargs": settings["chat_template_kwargs"]})]
        term["settings"] = dict(s, max_tokens=max_tokens, **SAMPLING)
        budget = max(600, int(a.budget_sec - (time.time() - t0)))
        with open(out / "terminal_run.log", "w") as lf:
            r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=budget)
        summ = work / "out" / "summary.json"
        if not summ.is_file():
            canary = (work / "out" / "canary.json")
            c = json.loads(canary.read_text()) if canary.is_file() else {}
            term["canary"] = c
            if c and not c.get("ok") and ("400" in str(c.get("error")) or "template" in str(c.get("error")).lower()):
                term["score"] = 0.0  # vLLM refused the model's own chat request (no usable chat template)
            raise RuntimeError(f"rollout.py run wrote no summary (exit {r.returncode}); canary: {str(c)[:400]}")
        sm = json.loads(summ.read_text())
        tb = (sm.get("per_suite") or {}).get("tblite") or {}
        term.update(score=round(tb.get("resolved", 0) / tb["planned"], 4) if tb.get("planned") else None,
                    planned=tb.get("planned"), resolved=tb.get("resolved"), categories=tb.get("categories"),
                    per_seed=tb.get("per_seed"), infra_lost_after_retry=sm.get("infra_lost_after_retry"),
                    retried_slots=sm.get("retried_slots"), run_seconds=sm.get("run_seconds"), relay=sm.get("relay"))
        shutil.copy2(summ, out / "terminal_summary.json")
        if not tb.get("planned"):
            # #22's runner stopped before it planned an attempt (its plan check, say): not measured, and said so
            tail = (out / "terminal_run.log").read_text(errors="replace")[-1200:]
            raise RuntimeError(f"#22's runner exited {sm.get('runner_rc')} with no TB-Lite attempt: {tail}")
    except Exception as e:  # noqa: BLE001
        term["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
        log(f"terminal part failed: {term['error'][:500]}")
    finally:
        stop(procs)
    for name in ("prep.json", "images.json", "canary.json", "toolkit.json"):
        if (work / "out" / name).is_file():
            shutil.copy2(work / "out" / name, out / f"terminal_{name}")
    if (work / "prep.log").is_file():
        shutil.copy2(work / "prep.log", out / "terminal_prep.log")
    runs_dirs = [d for d in (work / "out").glob("run*") if d.is_dir()] if (work / "out").is_dir() else []
    if runs_dirs:
        with tarfile.open(out / "terminal_attempts.tar.gz", "w:gz") as tf:
            for d in runs_dirs:
                tf.add(d, arcname=d.name)
    term["sec"] = round(time.time() - t0, 1)
    (out / "terminal.json").write_text(json.dumps(term, indent=1) + "\n")
    merge(out, term)
    log(f"terminal: score {term.get('score')} ({term.get('resolved')}/{term.get('planned')}); {term.get('error') or 'ok'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=["plan", "prep", "run"])
    ap.add_argument("--suite", required=True)
    ap.add_argument("--size", required=True, choices=list(SIZES))
    ap.add_argument("--ckpt", type=Path, default=Path("/app/loop/in/checkpoint"))
    ap.add_argument("--out", type=Path, default=Path("/app/eval/out"))
    ap.add_argument("--budget-sec", type=float, default=10 * 3600, help="time the run may take, serving included")
    a = ap.parse_args()
    if a.mode == "plan":
        print("yes" if runs(a.suite) else "no")
        return 0
    return prep(a) if a.mode == "prep" else run(a)


if __name__ == "__main__":
    sys.exit(main())
