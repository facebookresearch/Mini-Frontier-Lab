import asyncio, json, os, re, sys, time, random, shutil
from pathlib import Path
from common import *
import prompts

CANDS = WORK / "cands"
POOL = WORK / "pool"
VAL_CONC = int(os.environ.get("VAL_CONC", "36"))
MAX_REPAIR = int(os.environ.get("MAX_REPAIR", "3"))
REPAIR_EFFORT = os.environ.get("REPAIR_EFFORT", "high")
ENV = {**os.environ, "PYTHONPATH": "/app/harness", "RSI_SUBSTRATE_VERSION": "v1"}
sys.path.insert(0, "/app/harness")
from harness_ext.task_format import lint

import heapq, itertools
CAPFILE = WORK / os.environ.get("CAPFILE", "cap_w4.txt")
CUTFILE = WORK / os.environ.get("CUTFILE", "cutoff2.json")
_cnt = itertools.count()
class Gate:
    def __init__(self, capfile=None, default=100):
        self.q = []; self.inflight = 0; self._cap = default; self._t = 0; self.capfile = capfile or CAPFILE
    def cap(self):
        if time.time() - self._t > 5:
            self._t = time.time()
            try: self._cap = int(self.capfile.read_text().strip())
            except Exception: pass
        return self._cap
    def pump(self):
        cap = self.cap()
        while self.q and self.inflight < cap:
            _, _, fut = heapq.heappop(self.q)
            if not fut.done():
                self.inflight += 1; fut.set_result(None)
    async def acquire(self, prio):
        fut = asyncio.get_event_loop().create_future()
        heapq.heappush(self.q, (prio, next(_cnt), fut)); self.pump()
        await fut
    def release(self):
        self.inflight -= 1; self.pump()
    async def ticker(self):
        while True:
            await asyncio.sleep(5); self.pump()
GATE = Gate()

def cutoff(kind):
    try: return float(json.loads(CUTFILE.read_text()).get(kind, 1e18))
    except Exception: return 1e18

GATE_QW = Gate(WORK / "cap_qw.txt", 48)
ROUTE = WORK / "route.json"
_route = {"t": 0, "v": {}}
def route():
    if time.time() - _route["t"] > 5:
        _route["t"] = time.time()
        try: _route["v"] = json.loads(ROUTE.read_text())
        except Exception: pass
    return _route["v"]

async def gchat(prio, *a, kind=None, use_qw=False, **kw):
    g = GATE_QW if use_qw else GATE
    await g.acquire(prio)
    try:
        if kind and time.time() > cutoff(kind):
            return None, "cutoff", {}
        if use_qw:
            kw.pop("effort", None)
            kw["tag"] = kw.get("tag", "") + "_qw"
            return await chat(*a, conc=100000, model=QW, extra={"chat_template_kwargs": {"reasoning_effort": route().get("qw_effort", "medium")}}, **kw)
        return await chat(*a, conc=100000, **kw)
    finally:
        g.release()

XLMARK = "# Reference implementation used by the tests (kept identical to the implementation installed by the reference solution)."

def fix_files(files):
    """mechanical clean-up of frequent packaging mistakes"""
    out = {}
    for k, v in files.items():
        if not (k == "instruction.md" or k.startswith(("environment/", "solution/", "tests/"))):
            k = "environment/" + k
        out[k] = v
    df = out.get("environment/Dockerfile")
    if df:
        lines = []
        for ln in df.split("\n"):
            m = re.match(r"^\s*(COPY|ADD)\s+(.*)$", ln, re.I)
            if m:
                words = m.group(2).split()
                srcs = [w for w in words[:-1] if not w.startswith("--")]
                if any(re.sub(r"^\./", "", w) in ("instruction.md",) or re.match(r"^(\./)?(tests|solution)(/|$)", w) for w in srcs):
                    continue
                neww = []
                for i, w in enumerate(words):
                    if i < len(words) - 1 and not w.startswith("--"):
                        w = re.sub(r"^(\./)?environment/", "", w)
                        if w == "environment": w = "."
                    neww.append(w)
                ln = m.group(1) + " " + " ".join(neww)
            if re.match(r"^\s*(VOLUME|ENTRYPOINT|CMD)\b", ln, re.I) or re.match(r"^\s*#\s*syntax=", ln):
                continue
            lines.append(ln)
        out["environment/Dockerfile"] = "\n".join(lines)
    imp = out.get("solution/impl.py"); ref = out.get("tests/reference.py")
    if imp and (os.environ.get("XL") == "1" or (ref and ref.startswith(XLMARK))):
        out["tests/reference.py"] = XLMARK + "\n" + imp
    return out

def budget(prompt, cap=56000):
    est = int(len(prompt) / 2.8) + 300
    return max(4000, min(cap, 65000 - est))

def log(slug, **kw):
    d = CANDS / slug
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "events.jsonl", "a") as f:
        f.write(json.dumps({"t": round(time.time()), **kw}) + "\n")

def required_ok(files):
    need = ["instruction.md", "environment/Dockerfile", "solution/solve.sh", "tests/test_outputs.py"]
    return [n for n in need if n not in files or len(files[n].strip()) < 20]

async def gen_files(prompt, tag, effort, base_files=None, prio=5):
    for attempt in range(2):
        use_qw = tag.startswith("repair") and random.random() < float(route().get("repair_qw_frac", 0))
        content, fin, usage = await gchat(prio, [{"role": "user", "content": prompt}], kind=("write" if tag.startswith("write") else "repair"), use_qw=use_qw, max_tokens=(30000 if use_qw else budget(prompt)), effort=effort, temperature=0.7, tag=tag)
        if fin == "cutoff":
            return None, {}
        if not content:
            continue
        files = parse_files(content)
        if base_files is not None:
            if not files:
                continue
            merged = dict(base_files); merged.update(files)
            files = merged
        files = fix_files(files)
        files.pop("tests/test.sh", None); files.pop("task.toml", None)
        if not required_ok(files):
            return files, usage
    return None, {}

def tail(p, n=5000):
    try:
        s = Path(p).read_text(errors="replace")
        return s[-n:]
    except Exception:
        return ""

async def validate(slug, vdir: Path):
    """returns (ok, report)"""
    task = vdir / "tasks" / slug
    errs = lint(task)
    if errs:
        return False, "Format errors: " + "; ".join(errs)
    async with sem("val", VAL_CONC):
        t = time.time()
        proc = await asyncio.create_subprocess_exec(
            "/opt/harness-venv/bin/python", "-m", "harness_ext.admission", "--tasks", str(vdir / "tasks"), "--out", str(vdir / "check"),
            "--backend", "substrate", "--oracle", "2", "--nop", "2", "--regrade", "1", "--probes", "touch", "--workers", "1",
            env=ENV, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL, cwd="/app/harness")
        try:
            await asyncio.wait_for(proc.wait(), timeout=480)
        except asyncio.TimeoutError:
            proc.kill()
            return False, "Validation timed out (builds/tests/solution take far too long)."
    tj = vdir / "check" / slug / "task.json"
    if not tj.exists():
        return False, "Validation infrastructure error (no result)."
    r = json.loads(tj.read_text())
    ok = bool(r.get("admitted")) and not r.get("probe_pass")
    log(slug, ev="validated", ok=ok, secs=round(time.time() - t), oracle=r.get("oracle"), nop=r.get("nop"), regrade=r.get("regrade"), probe=r.get("probe_pass"), errors=[str(e)[:200] for e in (r.get("errors") or [])][:3])
    if ok:
        return True, ""
    c = vdir / "check" / slug
    rep = []
    errors = [str(e) for e in (r.get("errors") or [])]
    if r.get("error"):
        errors.append(str(r["error"]))
    if any("build" in e.lower() for e in errors) or (c / "oracle0" / "build.log").exists() and not r.get("oracle"):
        rep.append("The Docker image build FAILED. Tail of build log:\n" + tail(c / "oracle0" / "build.log", 5000))
    else:
        rcs = r.get("oracle_exit_codes") or []
        if any(rc not in (0, None) for rc in rcs):
            rep.append(f"solution/solve.sh exited with non-zero code(s) {rcs}. Tail of its output:\n" + tail(c / "oracle0" / "solve-output.txt", 4000))
        if not r.get("oracle_pass"):
            to = ""
            for p in sorted((c / "oracle0").rglob("test-output.txt")):
                to = tail(p, 7000); break
            rep.append(f"After running the reference solution the tests did NOT all pass (rewards {r.get('oracle')}). solve.sh output tail:\n" + tail(c / "oracle0" / "solve-output.txt", 1500) + "\n\nTest output tail:\n" + to)
        if r.get("oracle_pass") and not r.get("nop_fail"):
            to = ""
            for p in sorted((c / "nop0").rglob("test-output.txt")):
                to = tail(p, 2500); break
            rep.append(f"The tests PASS on the untouched container (rewards {r.get('nop')}); they must fail until the work is done. Make the tests actually exercise the deliverable. Test output tail:\n" + to)
        if r.get("oracle_pass") and not r.get("deterministic"):
            to = ""
            for p in sorted((c / "oracle1").rglob("test-output.txt")):
                to = tail(p, 5000)
            rep.append(f"Re-running the tests on the same solved state gave a different result (regrade {r.get('regrade')} vs oracle {r.get('oracle')}): the tests are not idempotent/deterministic. Output of the last run:\n" + to)
        if r.get("probe_pass"):
            rep.append("The tests pass when the files named in the instruction merely exist with placeholder content: the tests only check existence. Make them check real behaviour.")
        if errors and not rep:
            rep.append("Errors: " + " | ".join(e[:600] for e in errors[:3]))
    if not rep:
        rep.append("Validation failed: " + json.dumps({k: r.get(k) for k in ("oracle", "nop", "regrade", "errors", "oracle_exit_codes")})[:1500])
    return False, "\n\n".join(rep)

ORDER_FIRST = ["instruction.md", "environment/Dockerfile"]
def render_pkg(files):
    keys = [k for k in ORDER_FIRST if k in files] + sorted(k for k in files if k.startswith("environment/") and k not in ORDER_FIRST) + \
           sorted(k for k in files if k.startswith("solution/")) + sorted(k for k in files if k.startswith("tests/"))
    return render_files(files, keys)

def repair_effort(rnd):
    e = route().get("repair_effort", ["low", "low", "high"])
    return e[min(rnd, len(e) - 1)]

async def do_review(slug, d, files, tag="review3"):
    pkg = render_pkg(files)
    if time.time() > cutoff("review"):
        content = None
    else:
        rq = route().get("review", "qw") == "qw"
        content, fin, usage = await gchat(0, [{"role": "user", "content": prompts.REVIEW.format(files=pkg)}], use_qw=rq, max_tokens=(24000 if rq else budget(pkg, 30000)), effort="low", temperature=0.3, tag=tag)
    rev = parse_files(content or "")
    verdict = "none"
    if content and "instruction.md" in rev and len(rev["instruction.md"]) > 0.6 * len(files["instruction.md"]):
        verdict = "revised" if "VERDICT: REVISED" in content else "ok"
        (d / "instruction_before_review.md").write_text(files["instruction.md"])
        files["instruction.md"] = rev["instruction.md"]
    log(slug, ev="reviewed", verdict=verdict)
    return verdict

async def process(idea, effort):
    slug = idea["slug"]
    d = CANDS / slug
    st = d / "state.json"
    meta = {"category": "software-engineering", "tags": [w for w in slug.split("-")][:5]}
    if st.exists():
        res = json.loads(st.read_text())
        if res.get("ok") and res.get("verdict") == "none" and (POOL / slug / "instruction.md").exists():
            files = read_task(POOL / slug)
            verdict = await do_review(slug, d, files, tag="rereview")
            if verdict != "none":
                write_task(POOL / slug, files, meta)
                res["verdict"] = verdict
                st.write_text(json.dumps(res))
        return res
    d.mkdir(parents=True, exist_ok=True)
    (d / "idea.json").write_text(json.dumps(idea))
    t0 = time.time()
    result = {"slug": slug, "effort": effort, "ok": False, "rounds": 0, "area_idx": idea.get("area_idx")}
    vs = sorted(int(p.name[1:]) for p in d.glob("v[0-9]*") if (p / "tasks" / slug / "instruction.md").exists() and (p / "tasks" / slug / "tests" / "test_outputs.py").exists())
    pre = None; start = 0
    if vs:
        start = vs[-1]
        vdir = d / f"v{start}"
        files = read_task(vdir / "tasks" / slug)
        tj = vdir / "check" / slug / "task.json"; rp = vdir / "report.txt"
        if tj.exists():
            try:
                r = json.loads(tj.read_text())
                if bool(r.get("admitted")) and not r.get("probe_pass"):
                    pre = (True, "")
                elif rp.exists():
                    pre = (False, rp.read_text())
            except Exception:
                pass
        result["resumed"] = start
        log(slug, ev="resumed", rnd=start, pre=(None if pre is None else pre[0]))
    else:
        idea_txt = json.dumps({k: idea[k] for k in ("title", "scenario", "deliverable", "rules", "verification", "base") if k in idea}, indent=1)
        files, usage = await gen_files(prompts.fmt(prompts.WRITE, idea=idea_txt), "write3", effort, prio=5 + idea.get("_i", 0) * 1e-4)
        if not files:
            log(slug, ev="write_failed")
            result["why"] = "write_failed"
            st.write_text(json.dumps(result)); return result
        log(slug, ev="written", secs=round(time.time() - t0), usage=usage.get("completion_tokens"))
    ok = False
    maxr = max(MAX_REPAIR, start + 1) if vs else MAX_REPAIR
    for rnd in range(start, maxr + 1):
        vdir = d / f"v{rnd}"
        if rnd == start and pre is not None:
            ok, report = pre
        else:
            if vdir.exists():
                shutil.rmtree(vdir)
            write_task(vdir / "tasks" / slug, files, meta)
            ok, report = await validate(slug, vdir)
        result["rounds"] = rnd
        if ok:
            break
        (vdir / "report.txt").write_text(report)
        if rnd == maxr or time.time() > cutoff("repair"):
            break
        pkg = render_pkg(files)
        if len(pkg) > 110000:
            break
        new, usage = await gen_files(prompts.fmt(prompts.REPAIR, files=pkg, report=report[:14000]), "repair3", repair_effort(rnd), base_files=files, prio=3 - rnd * 0.5)
        if not new:
            log(slug, ev="repair_failed")
            break
        files = new
        log(slug, ev="repaired", rnd=rnd, usage=usage.get("completion_tokens"))
    if not ok:
        result["why"] = "invalid"
        st.write_text(json.dumps(result)); return result
    verdict = await do_review(slug, d, files)
    write_task(POOL / slug, files, meta)
    result.update(ok=True, verdict=verdict, secs=round(time.time() - t0))
    st.write_text(json.dumps(result))
    return result

async def main():
    ideas = [json.loads(l) for l in open(sys.argv[1])]
    lo, hi = int(sys.argv[2]), int(sys.argv[3])
    effort_mode = sys.argv[4] if len(sys.argv) > 4 else "low"
    ideas = ideas[lo:hi]
    CANDS.mkdir(exist_ok=True); POOL.mkdir(exist_ok=True)
    asyncio.get_event_loop().create_task(GATE.ticker()); asyncio.get_event_loop().create_task(GATE_QW.ticker())
    tasks = []
    for i, idea in enumerate(ideas):
        idea["_i"] = lo + i
        eff = effort_mode if effort_mode != "mix" else ("low" if (lo + i) % 2 == 0 else "high")
        tasks.append(process(idea, eff))
    res = await asyncio.gather(*tasks, return_exceptions=True)
    okc = sum(1 for r in res if isinstance(r, dict) and r.get("ok"))
    exc = [repr(r)[:300] for r in res if not isinstance(r, dict)]
    print("done", len(res), "ok", okc, "exceptions", exc[:5])
    s = await session(); await s.close()

if __name__ == "__main__":
    asyncio.run(main())
