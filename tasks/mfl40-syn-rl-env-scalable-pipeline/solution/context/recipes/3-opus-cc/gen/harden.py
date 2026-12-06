import json, os, re, sys, time, shutil, traceback, concurrent.futures as cf
from pathlib import Path
sys.path.insert(0, "/app/gen"); sys.path.insert(0, "/app/harness")
from llm import chat
import prompts as P
import pipeline as PL
import review as R

HARDEN_PROMPT = """Below is a complete Harbor task (an RL environment for terminal AI agents). In trials, a strong AI agent solved it easily ({note}). It is far too easy. Rewrite it into a substantially HARDER version of the same scenario, so that a strong but hurried agent would fail at least one check most of the time, while staying completely fair and fully specified.

Required changes:
- Expand the specification to at least 15 precise rules / edge cases, each stated explicitly in the instruction and each exercised by hidden test inputs. Several rules must interact (e.g. deduplication after normalisation; rounding after conversion with a stated mode such as decimal ROUND_HALF_UP; tie-breaks on derived fields; malformed records that must be reported AND excluded from aggregates; inclusive/exclusive boundaries; empty groups; unicode; time zones).
- Make the main deliverable a program/tool (if it is not already) that the tests run on SEVERAL fresh hidden input files that the tests generate with a fixed seed, comparing against a reference implementation in tests/ (e.g. tests/reference.py). The sample data in the image must not exhibit every edge case.
- Add a second deliverable or mode with an exact format (e.g. an error report, a summary, an extra subcommand/flag) that interacts with the first.
- For fixing/debugging tasks: enlarge the codebase and plant more independent subtle bugs (5-8 in total, no hint comments), each breaking a different specified behaviour.
- 12-25 focused test functions with clear assertion messages.

Rules (as before): the instruction must state EVERYTHING the tests check, exactly and without contradictions (examples included); tests deterministic, idempotent, scratch files only in /tmp, subprocess timeouts; the solution computes results (never hardcodes outputs), exits 0, runs in < 10 minutes; Dockerfile offline with WORKDIR /app right after FROM, pinned pip versions that exist in the mirror (keep the versions already used) and pytest==8.4.1; tests/test.sh unchanged; no network at agent or test time; the agent cannot install anything.

{files}

Output the COMPLETE new versions of every file you change (instruction.md, environment files, solution/solve.sh, tests/...) using blocks:
<<<FILE relative/path>>>
content
<<<END>>>
To delete a file, output it with the single line __DELETE__ as content. Output nothing else after the files."""

def harden_one(slug: str, src_root: Path, note: str, max_repairs=2):
    st_file = PL.STATE / f"{slug}.harden.json"
    if st_file.exists():
        return json.loads(st_file.read_text())
    tdir = src_root / slug
    st = {"slug": slug}
    try:
        cur = {str(p.relative_to(tdir)): p.read_text() for p in tdir.rglob("*") if p.is_file() and p.name != "task.toml"}
        import tomllib
        idea = {"category": tomllib.loads((tdir / "task.toml").read_text())["metadata"]["category"]}
        msg = HARDEN_PROMPT.format(note=note, files=R.task_files_text(tdir))
        content, _, _, fin = chat([{"role": "system", "content": P.GEN_SYSTEM}, {"role": "user", "content": msg}],
                                  max_tokens=60000, temperature=0.7, thinking=True)
        fixes = PL.parse_files(content)
        if not fixes:
            st["status"] = "nofiles"; st_file.write_text(json.dumps(st)); return st
        cand = Path("/app/gen/harden_tmp") / slug
        cur = PL.write_task(cand, fixes, idea, base=cur)
        gen_msg = msg
        for r in range(max_repairs + 1):
            v = PL.validate(cand, PL.VAL / slug / f"h{r}")
            PL.log("HVAL", slug, f"h{r}", "OK" if v["ok"] else "FAIL", v["summary"][:150])
            if v["ok"]:
                break
            if r == max_repairs:
                st["status"] = "failed"; st_file.write_text(json.dumps(st)); return st
            rmsg = P.REPAIR_PROMPT.format(summary=v["summary"], logs=v["logs"][-14000:])
            c2, _, _, _ = chat([{"role": "system", "content": P.GEN_SYSTEM}, {"role": "user", "content": gen_msg},
                                {"role": "assistant", "content": PL.blocks(cur)}, {"role": "user", "content": rmsg}],
                               max_tokens=50000, temperature=0.6, thinking=True)
            f2 = PL.parse_files(c2)
            if f2:
                cur = PL.write_task(cand, f2, idea, base=cur)
        # review the hardened version in place
        hard_root = Path("/app/gen/hardened"); hard_root.mkdir(exist_ok=True)
        if (hard_root / slug).exists(): shutil.rmtree(hard_root / slug)
        shutil.copytree(cand, hard_root / slug)
        rs = review_inplace(slug, hard_root)
        st["status"] = "ok"; st["review"] = rs
    except Exception:
        st["status"] = "error"; st["error"] = traceback.format_exc()[-1500:]
    st_file.write_text(json.dumps(st))
    PL.log("HARDEN", slug, st.get("status"))
    return st

def review_inplace(slug, root: Path):
    tdir = root / slug
    content, _, _, fin = chat([{"role": "user", "content": R.REVIEW_PROMPT.format(files=R.task_files_text(tdir))}],
                              max_tokens=40000, temperature=0.3, thinking=True)
    if "VERDICT: PASS" in content and "VERDICT: FIX" not in content:
        return "pass"
    fixes = PL.parse_files(content)
    if not fixes:
        return "fix-noapply"
    cur = {str(p.relative_to(tdir)): p.read_text() for p in tdir.rglob("*") if p.is_file() and p.name != "task.toml"}
    import tomllib
    idea = {"category": tomllib.loads((tdir / "task.toml").read_text())["metadata"]["category"]}
    cand = Path("/app/gen/review_tmp") / (slug + "-h")
    PL.write_task(cand, fixes, idea, base=cur)
    v = PL.validate(cand, PL.VAL / slug / "hreview")
    if v["ok"]:
        shutil.rmtree(tdir); shutil.copytree(cand, tdir)
        return "fixed"
    return "fix-failed"
