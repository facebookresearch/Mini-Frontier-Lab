"""Final quality pass: judge each task like the grader's quality judge; if the instruction has problems (missing tested
requirements, contradictions, leftover deliberation), take the model's corrected instruction.md.
usage: finaljudge.py POOL LIST OUTLOG"""
import asyncio, json, re, sys
from pathlib import Path
sys.path.insert(0, '/root/work')
from llm import chat, parse_files
from taskio import read_task_files, files_to_text

PROMPT = """You are the quality judge for an automatically graded terminal task (Harbor format). The agent sees only
instruction.md and the container; tests/ are hidden and run afterwards.

Check these criteria strictly:
A. instruction.md states everything the tests check (paths, formats, rounding, ordering, edge cases, exit codes, messages).
B. Nothing in instruction.md (including examples) contradicts the tests or the reference solution.
C. instruction.md is a clean final specification: no deliberation, self-corrections ("wait", "actually"), alternative
   designs, or notes about a reference solution.
D. Output files and data formats are named exactly.

Task files:
{files}

Answer with exactly one line `VERDICT: PASS` if all criteria hold, or `VERDICT: FIX` followed by a short list of the
problems and then the complete corrected instruction.md as a block:
===FILE: instruction.md===
<full corrected instruction>
===END===
The corrected instruction must keep every existing requirement and the task's difficulty; only add the missing precise
requirements, fix contradictions, and remove deliberation. Never reveal hidden test data or the solution."""

async def one(sem, pool, name):
    files = read_task_files(pool / name)
    files = {k: v for k, v in files.items() if k in ("instruction.md", "solution/solve.sh") or k.startswith("tests/")}
    async with sem:
        try:
            r = await chat([{"role": "user", "content": PROMPT.format(files=files_to_text(files, 25000))}],
                           max_tokens=10000, temperature=0.2, thinking=False)
        except Exception as e:
            return {"name": name, "verdict": "error", "err": str(e)[:200]}
    txt = r["content"]
    rec = {"name": name, "verdict": "FIX" if "VERDICT: FIX" in txt else ("PASS" if "VERDICT: PASS" in txt else "?")}
    if rec["verdict"] == "FIX":
        new = parse_files(txt).get("instruction.md")
        old = (pool / name / "instruction.md").read_text()
        if new and len(new) >= 0.8 * len(old) and len(new) < 3 * len(old) + 4000:
            (pool / name / "instruction.md.new").write_text(new)
            rec["fixed"] = True
        rec["problems"] = txt.split("===FILE")[0][:800]
    return rec

async def main():
    pool = Path(sys.argv[1]); names = [l.strip() for l in open(sys.argv[2]) if l.strip()]
    sem = asyncio.Semaphore(int(sys.argv[4]) if len(sys.argv) > 4 else 200)
    async def logged(n):
        r = await one(sem, pool, n)
        with open(sys.argv[3], "a") as f:
            f.write(json.dumps(r) + "\n")
        return r
    recs = await asyncio.gather(*[logged(n) for n in names])
    from collections import Counter
    print(Counter(r["verdict"] for r in recs), sum(1 for r in recs if r.get("fixed")), "fixed")

asyncio.run(main())
