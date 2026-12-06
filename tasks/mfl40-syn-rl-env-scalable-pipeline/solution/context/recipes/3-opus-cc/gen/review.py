import json, os, re, sys, time, shutil, threading, traceback, concurrent.futures as cf
from pathlib import Path
sys.path.insert(0, "/app/gen"); sys.path.insert(0, "/app/harness")
os.environ.setdefault("RSI_SUBSTRATE_VERSION", "v1")
from llm import chat
import prompts as P
import pipeline as PL

REVIEW_PROMPT = """You are a strict quality reviewer of a Harbor task (an RL environment for terminal AI agents). The agent sees only instruction.md and the container built from environment/; after it finishes, tests/test.sh runs pytest on tests/test_outputs.py in the same container; reward is 1 only if all tests pass. solution/solve.sh is the reference solution (it already passes the tests).

Check these criteria very carefully, one by one:
1. The instruction states EVERYTHING the tests check (every path, file name, format, field name, ordering, rounding, edge-case rule, exit code, message text). List every test assertion and confirm the instruction specifies it unambiguously. Any requirement that a careful agent could not infer from the instruction is a defect.
2. Nothing in the instruction (including its examples) contradicts the tests or the reference solution.
3. The tests check what the instruction asks for (not something else, not less: e.g. the main deliverable must actually be verified).
4. No obvious shortcut: expected outputs are not readable from the environment; tests that run the agent's program use fresh inputs; tests recompute expectations instead of trusting agent-provided values.
5. The solution computes its result instead of writing hardcoded outputs.
6. Output files and data formats are named exactly (absolute paths, exact names).
7. Python dependencies are pinned (== versions) in the Dockerfile; nothing needs network at agent or test time.
8. The tests are deterministic and robust (no flaky timing, tolerances where floats are compared, no dependence on dict/set iteration order unless specified).

{files}

If all criteria are fully satisfied, answer with exactly the line: VERDICT: PASS
Otherwise answer with the line VERDICT: FIX, then a short list of the defects, then the COMPLETE corrected versions of only the files that must change (usually instruction.md, sometimes tests or solution), using blocks:
<<<FILE relative/path>>>
content
<<<END>>>
Prefer fixing the instruction (stating the missing details exactly as the tests expect them) over weakening the tests. Keep the task equally hard or harder. Do not change tests/test.sh."""

def task_files_text(tdir: Path, limit=60000):
    parts = []
    order = ["instruction.md", "environment/Dockerfile"]
    rest = sorted(str(p.relative_to(tdir)) for p in tdir.rglob("*") if p.is_file() and str(p.relative_to(tdir)) not in order and not str(p.relative_to(tdir)).startswith("task.toml"))
    for rel in order + rest:
        p = tdir / rel
        try:
            t = p.read_text()
        except Exception:
            continue
        if len(t) > 20000:
            t = t[:20000] + "\n...[truncated]...\n"
        parts.append(f"<<<FILE {rel}>>>\n{t}<<<END>>>")
    s = "\n".join(parts)
    return s[:limit]

def review_one(slug: str, src_root: Path, dst_root: Path, which: str = "ds"):
    st_file = PL.STATE / f"{slug}.review.json"
    if st_file.exists():
        return json.loads(st_file.read_text())
    tdir = src_root / slug
    st = {"slug": slug}
    try:
        content, _, _, fin = chat([{"role": "user", "content": REVIEW_PROMPT.format(files=task_files_text(tdir))}],
                                  max_tokens=40000, temperature=0.3, thinking=True, which=which)
        st["reviewer"] = which
        if "VERDICT: PASS" in content and "VERDICT: FIX" not in content:
            st["verdict"] = "pass"
            if dst_root != src_root:
                if (dst_root / slug).exists(): shutil.rmtree(dst_root / slug)
                shutil.copytree(tdir, dst_root / slug)
        else:
            fixes = PL.parse_files(content)
            st["verdict"] = "fix"; st["issues"] = content.split("<<<FILE")[0][-3000:]
            if not fixes:
                st["applied"] = False
                if dst_root != src_root:
                    if (dst_root / slug).exists(): shutil.rmtree(dst_root / slug)
                    shutil.copytree(tdir, dst_root / slug)
            else:
                cur = {str(p.relative_to(tdir)): p.read_text() for p in tdir.rglob("*") if p.is_file() and p.name != "task.toml"}
                idea = {"category": "misc"}
                try:
                    import tomllib
                    idea["category"] = tomllib.loads((tdir / "task.toml").read_text())["metadata"]["category"]
                except Exception:
                    pass
                cand = Path("/app/gen/review_tmp") / slug
                PL.write_task(cand, fixes, idea, base=cur)
                v = PL.validate(cand, PL.VAL / slug / "review")
                st["revalidated"] = v["ok"]; st["val_summary"] = v["summary"]
                if dst_root.exists():
                    if (dst_root / slug).exists(): shutil.rmtree(dst_root / slug)
                    shutil.copytree(cand if v["ok"] else tdir, dst_root / slug)
                st["applied"] = v["ok"]
    except Exception as e:
        st["error"] = traceback.format_exc()[-1500:]
    st_file.write_text(json.dumps(st))
    PL.log("REVIEW", slug, st.get("verdict"), st.get("applied"), st.get("val_summary", "")[:120])
    return st
