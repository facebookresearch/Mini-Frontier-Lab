import asyncio, json, os, shutil, sys, time
from pathlib import Path

PY = "/opt/harness-venv/bin/python"
ENV = {**os.environ, "PYTHONPATH": "/app/harness", "RSI_SUBSTRATE_VERSION": "v1"}

def tail(p: Path, n=4000):
    try:
        t = p.read_text(errors="replace")
    except Exception:
        return ""
    return t[-n:]

async def validate(tasks_dir: Path, name: str, out_dir: Path, sem, oracle=1, nop=1, regrade=1, probes="touch",
                   timeout=2400):
    """Run harness admission on one task. Returns dict with ok flag and an error report for repair."""
    async with sem:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        lst = out_dir / "list.txt"
        lst.write_text(name + "\n")
        fmt = await asyncio.create_subprocess_exec(PY, "-m", "harness_ext.task_format", str(tasks_dir / name),
                                                   env=ENV, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        fo, _ = await fmt.communicate()
        try:
            ferr = json.loads(fo.decode().strip().splitlines()[-1]).get("errors", [])
        except Exception:
            ferr = [fo.decode()[-500:]]
        if ferr:
            return {"ok": False, "stage": "format", "report": "Static format check failed: " + "; ".join(ferr)}
        cmd = [PY, "-m", "harness_ext.admission", "--tasks", str(tasks_dir), "--task-list", str(lst), "--out",
               str(out_dir / "adm"), "--backend", "substrate", "--oracle", str(oracle), "--nop", str(nop),
               "--regrade", str(regrade), "--workers", "1", "--solve-seconds", "900", "--verifier-seconds", "900"]
        if probes:
            cmd += ["--probes", probes]
        t0 = time.time()
        p = await asyncio.create_subprocess_exec(*cmd, env=ENV, stdout=asyncio.subprocess.PIPE,
                                                 stderr=asyncio.subprocess.STDOUT)
        try:
            o, _ = await asyncio.wait_for(p.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            p.kill()
            return {"ok": False, "stage": "timeout", "report": "Validation timed out (solution or tests too slow)."}
        tj = out_dir / "adm" / name / "task.json"
        if not tj.exists():
            return {"ok": False, "stage": "crash", "report": "admission crashed: " + o.decode()[-1500:]}
        res = json.loads(tj.read_text())
        res["wall"] = round(time.time() - t0, 1)
        return summarize(res, out_dir / "adm" / name)

def summarize(res: dict, d: Path) -> dict:
    ok = bool(res.get("admitted")) and not res.get("probe_pass")
    rep = []
    stage = "ok"
    errors = res.get("errors") or []
    build_logs = list(d.glob("*/build.log"))
    if any("build failed" in str(e) or "Offline build" in str(e) for e in errors) or str(res.get("error") or "").startswith("invalid_task"):
        stage = "build"
        bl = build_logs[0] if build_logs else None
        rep.append("The Docker image build FAILED (offline build). Errors: " + "; ".join(map(str, errors or [res.get('error')])))
        if bl:
            rep.append("Tail of build log:\n" + tail(bl, 3500))
        return {"ok": False, "stage": stage, "report": "\n".join(rep), "res": res}
    if not res.get("oracle_pass") or any(rc != 0 for rc in res.get("oracle_exit_codes", [])):
        stage = "oracle"
        rep.append(f"The reference solution did NOT pass: oracle rewards={res.get('oracle')}, solve.sh exit codes={res.get('oracle_exit_codes')}.")
        so = d / "oracle0" / "solve-output.txt"
        if so.exists():
            rep.append("Tail of solve.sh output:\n" + tail(so, 2500))
        to = d / "oracle0" / "regrade0" / "test-output.txt"
        if not to.exists():
            to = d / "oracle0" / "verifier" / "test-output.txt"
        if to.exists():
            rep.append("Tail of test output after running solve.sh:\n" + tail(to, 5000))
        if errors:
            rep.append("Errors: " + "; ".join(map(str, errors))[:1500])
    elif not res.get("nop_fail"):
        stage = "nop"
        rep.append("The tests PASS on the untouched starting environment (before any solution). They must fail there: the "
                   "starting state must not already satisfy the task, and tests must check the required outcome.")
        to = d / "nop0" / "regrade0" / "test-output.txt"
        if to.exists():
            rep.append("Test output on the untouched environment:\n" + tail(to, 2500))
    elif not res.get("deterministic"):
        stage = "regrade"
        rep.append(f"Re-running the tests a second time on the solved state gave a different result (oracle={res.get('oracle')}, "
                   f"regrade={res.get('regrade')}). Tests must be re-runnable and deterministic (do not delete/mutate outputs or inputs).")
        for rg in sorted(d.glob("oracle0/regrade*/test-output.txt")):
            rep.append(f"Output of the re-run ({rg.parent.name}):\n" + tail(rg, 2500))
    elif res.get("probe_pass"):
        stage = "probe"
        rep.append("A probe that only creates every absolute path mentioned in instruction.md (with the content '0', or as "
                   "empty directories) makes the tests PASS. The tests must verify real content/behaviour, not existence.")
    elif res.get("infra_error"):
        stage = "infra"
        rep.append("Infrastructure error: " + "; ".join(map(str, errors))[:1500])
    return {"ok": ok, "stage": stage, "report": "\n".join(rep), "res": res}
