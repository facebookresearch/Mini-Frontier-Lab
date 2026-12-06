"""Strengthen the tests of validated pool tasks with seeded randomized differential tests.
usage: harden.py <slug list file> [conc]"""
import asyncio, json, os, sys, time, shutil, re
os.environ.setdefault("CAPFILE", "cap_h.txt")
import orch4
from orch4 import *

HARDEN = """You are strengthening the hidden test-suite of a benchmark task for terminal-using AI agents. The package below passed validation (the reference solution passes all current tests). However the current tests are too weak: an implementation that handles the documented examples but gets rule interactions, boundaries, tie-breaks, rounding or unusual-but-valid inputs wrong would still pass.

# Package
{files}

# Your job
Write ADDITIONAL Python test code that will be appended verbatim to the end of `tests/test_outputs.py` (so it can use every import, helper and reference function already defined in that file; add any imports you need).
- Add 4 to 8 new test functions named `test_fuzz_*` / `test_edge_*`.
- At least 3 of them must be seeded randomized differential tests: build inputs with `random.Random(<fixed integer seed>)` (never the global random state, never time-dependent), at least 200 generated cases per test, deliberately mixing ALL rules of the instruction in combination, with boundary values, ties, duplicates, empty/degenerate inputs and - if the instruction defines the behaviour for invalid input - invalid inputs too. Run the agent's deliverable on each case exactly the way the existing tests invoke it and compare its complete output exactly with a reference implementation.
- Reference implementation: it must behave EXACTLY like the reference solution. Copy the solution's core logic verbatim into functions named `_ref_*` in your code (or reuse reference functions already present in the test file, if they are complete). Never hard-code expected outputs worked out by hand.
- Stay strictly inside the input domain for which the instruction defines the behaviour; do not test anything the instruction leaves undefined, and do not test implementation details.
- Use small inputs so each case is fast; give every subprocess call a timeout; all added tests together must finish within about 60 seconds. Use fresh temporary directories/files and clean up; never modify the deliverable or leave state behind that would change a second run of the suite.
- If the task's deliverable is not a program/function whose behaviour can be exercised on fresh inputs (e.g. a one-off system repair), reply with the single line NOT_APPLICABLE.

# Output format
Exactly one block, no markdown fences, no commentary:
<<<FILE tests/appendix.py>>>
...python code to append...
<<<END>>>"""

FIX = """Additional test code was appended to the hidden tests of a benchmark task, but with it the tests no longer pass on the reference solution (or validation failed otherwise). The reference solution, the instruction and the original tests are FROZEN and correct by definition; the appended code is wrong (bad reference port, input outside the specified domain, wrong invocation, slowness, nondeterminism...).

# Package (original, validated)
{files}

# Appended code (tests/appendix.py)
{appendix}

# Validation report
{report}

Fix the appended code so that it passes on the reference solution while staying a strict test (keep the randomized differential tests; remove a test only if it cannot be made correct). Output the complete corrected appended code:
<<<FILE tests/appendix.py>>>
...
<<<END>>>"""

SEP = "\n\n# ---------------------------------------------------------------------------\n# Additional randomized differential and edge-case tests\n# ---------------------------------------------------------------------------\n"

def get_app(content):
    app = parse_files(content or "").get("tests/appendix.py")
    if app and "def test_" in app: return app
    m = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", content or "", re.S)
    m = [x for x in m if "def test_" in x]
    if m: return max(m, key=len)
    if content and "def test_" in content and "<<<FILE" not in content and "```" not in content: return content
    return None

async def harden(slug):
    d = CANDS / slug
    hj = d / "harden.json"
    if hj.exists():
        return json.loads(hj.read_text())
    cl = d / "harden.claim"
    if cl.exists():
        return {"slug": slug, "ok": False, "why": "claimed"}
    cl.write_text(str(time.time()))
    src = POOL / slug
    if not (src / "tests/test_outputs.py").exists():
        return {"slug": slug, "ok": False, "why": "nopool"}
    meta = {"category": "software-engineering", "tags": [w for w in slug.split("-")][:5]}
    files = read_task(src)
    pkg = render_pkg(files)
    res = {"slug": slug, "ok": False}
    if len(pkg) > 90000:
        res["why"] = "too_big"; hj.write_text(json.dumps(res)); return res
    content, fin, usage = await gchat(4, [{"role": "user", "content": HARDEN.format(files=pkg)}], max_tokens=budget(pkg, 24000), effort="low", temperature=0.5, tag="harden")
    if content and "NOT_APPLICABLE" in content and "<<<FILE" not in content:
        res["why"] = "not_applicable"; hj.write_text(json.dumps(res)); return res
    app = get_app(content)
    if not app or "def test_" not in app:
        res["why"] = "no_appendix"; hj.write_text(json.dumps(res)); return res
    return await rounds(slug, d, src, files, meta, res, app, pkg, 0)

def drop_failed(app, report):
    """mechanically remove appended test functions that fail on the reference solution"""
    import ast
    names = set(re.findall(r"^(?:FAILED|ERROR) \S*test_outputs\.py::(\w+)", report, re.M))
    if not names: return None
    try: tree = ast.parse(app)
    except SyntaxError: return None
    lines = app.split("\n"); kill = set(); found = False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            start = min([node.lineno] + [dec.lineno for dec in node.decorator_list]) - 1
            kill.update(range(start, node.end_lineno)); found = True
    if not found: return None
    out = "\n".join(l for i, l in enumerate(lines) if i not in kill)
    if "def test_" not in out or "random" not in out: return None
    return out

async def rounds(slug, d, src, files, meta, res, app, pkg, first, report=None):
    hj = d / "harden.json"
    for rnd in range(first, 3):
        if report is not None:
            app2 = None
            if rnd == 1:
                content, fin, usage = await gchat(2, [{"role": "user", "content": FIX.format(files=pkg, appendix=app, report=report[:9000])}], max_tokens=budget(pkg, 24000), effort="low", temperature=0.4, tag="harden_fix")
                app2 = get_app(content)
                if not app2:
                    (d / "fix_reply.txt").write_text(content or "")
                    log(slug, ev="harden_fix_noparse", fin=fin, n=len(content or ""))
            if not app2:
                app2 = drop_failed(app, report)
                if not app2: break
                log(slug, ev="harden_drop", rnd=rnd)
            app = app2
        nf = dict(files)
        nf["tests/test_outputs.py"] = files["tests/test_outputs.py"].rstrip("\n") + SEP + app
        vdir = d / f"h{rnd}"
        if vdir.exists(): shutil.rmtree(vdir)
        write_task(vdir / "tasks" / slug, nf, meta)
        ok, report = await validate(slug, vdir)
        if ok:
            verdict = await do_review(slug, d, nf, tag="review_h")
            (d / "pool_before_harden").mkdir(exist_ok=True)
            if not (d / "pool_before_harden" / slug).exists():
                shutil.copytree(src, d / "pool_before_harden" / slug)
            write_task(POOL / slug, nf, meta)
            res.update(ok=True, rounds=rnd, verdict=verdict, added=app.count("def test_")); res.pop("why", None)
            log(slug, ev="hardened", rnd=rnd, added=app.count("def test_"))
            hj.write_text(json.dumps(res)); return res
        (vdir / "report.txt").write_text(report)
    res["why"] = "invalid"
    log(slug, ev="harden_failed")
    hj.write_text(json.dumps(res)); return res

async def redo(slug):
    """retry a failed hardening by dropping the appended tests that failed in round h0"""
    d = CANDS / slug; hj = d / "harden.json"; src = POOL / slug
    try:
        res = json.loads(hj.read_text())
        if res.get("ok") or res.get("why") != "invalid" or res.get("redo"): return res
        t = (d / "h0" / "tasks" / slug / "tests" / "test_outputs.py").read_text()
        report = (d / "h0" / "report.txt").read_text()
    except Exception as e:
        return {"slug": slug, "ok": False, "why": "redo_missing"}
    if SEP not in t: return {"slug": slug, "ok": False, "why": "redo_nosep"}
    app = t.split(SEP)[-1]
    meta = {"category": "software-engineering", "tags": [w for w in slug.split("-")][:5]}
    files = read_task(src)
    res = {"slug": slug, "ok": False, "redo": True}
    hj.write_text(json.dumps(dict(res, why="invalid")))
    return await rounds(slug, d, src, files, meta, res, app, render_pkg(files), 2, report=report)

async def main():
    fn = harden
    if sys.argv[1] == "--redo":
        fn = redo; sys.argv.pop(1)
    slugs = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    asyncio.get_event_loop().create_task(orch4.GATE.ticker()); asyncio.get_event_loop().create_task(orch4.GATE_QW.ticker())
    res = await asyncio.gather(*[fn(s) for s in slugs], return_exceptions=True)
    import collections
    c = collections.Counter((r.get("ok"), r.get("why")) if isinstance(r, dict) else ("exc", repr(r)[:80]) for r in res)
    print("harden done", dict(c))
    s = await session(); await s.close()

if __name__ == "__main__":
    asyncio.run(main())
