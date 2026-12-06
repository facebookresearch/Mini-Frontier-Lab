"""Fairness judge over sampled failures: for each task with a failed attempt, ask the model whether the failing checks
enforce anything the instruction does not state (or contradicts); if so, rewrite instruction.md to state it.
usage: judge.py SAMPLES_ROOT SNAP_DIR POOL_DIR"""
import asyncio, json, os, re, shutil, sys
from pathlib import Path
sys.path.insert(0, '/root/work')
from llm import chat, parse_files
from taskio import read_task_files, files_to_text

PROMPT = """You are a strict reviewer of an automatically graded terminal task. An AI agent attempted the task and FAILED
the tests. Decide whether the failure is the agent's fault, or whether a failing check enforces something that the
instruction does not state, states ambiguously, or contradicts.

Task files (instruction.md is all the agent saw; tests are hidden from the agent):
{files}

Failing test output from the agent's attempt:
{output}

Answer in this exact format:
VERDICT: FAIR   (every failing check is clearly required by instruction.md)
or
VERDICT: UNFAIR (some failing check enforces an unstated/ambiguous/contradicted requirement)
REASON: <one short paragraph>

If UNFAIR, then also output a corrected instruction.md that states the missing requirement(s) precisely (rules, not the
hidden test data or the solution), as a block:
===FILE: instruction.md===
<full new instruction>
===END==="""

async def one(sem, name, outs, snap, pool):
    files = read_task_files(pool / name)
    files = {k: v for k, v in files.items() if k == "instruction.md" or k.startswith("tests/") or k == "solution/solve.sh"}
    out = "\n\n".join(o[-3500:] for o in outs[:2])
    async with sem:
        r = await chat([{"role": "user", "content": PROMPT.format(files=files_to_text(files, 30000), output=out)}],
                       max_tokens=12000, temperature=0.3, thinking=False)
    txt = r["content"]
    verdict = "UNFAIR" if re.search(r"VERDICT:\s*UNFAIR", txt) else ("FAIR" if re.search(r"VERDICT:\s*FAIR", txt) else "?")
    rec = {"name": name, "verdict": verdict, "reason": (re.search(r"REASON:(.*)", txt) or [None, ""])[1][:500]}
    if verdict == "UNFAIR":
        nf = parse_files(txt).get("instruction.md")
        if nf and len(nf) > 200:
            (pool / name / "instruction.md.new").write_text(nf)
            rec["fixed"] = True
    return rec

async def main():
    root, snap, pool = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    done = set()
    jl = pool.parent / "judge_log.jsonl"
    if jl.exists():
        done = {json.loads(l)["name"] for l in open(jl)}
    fails = {}
    for res in root.glob("*/out/run/*/result.json"):
        r = json.loads(res.read_text())
        if r.get("category") == "unresolved":
            name = res.parent.name.rsplit("--seed-", 1)[0]
            to = res.parent / "verifier" / "test-output.txt"
            if to.exists():
                fails.setdefault(name, []).append(to.read_text(errors="replace"))
    sem = asyncio.Semaphore(64)
    todo = [n for n in fails if n not in done and (pool / n).exists()]
    recs = await asyncio.gather(*[one(sem, n, fails[n], snap, pool) for n in todo])
    with open(jl, "a") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(Counter(r["verdict"] for r in recs), sum(1 for r in recs if r.get("fixed")), "fixed")

asyncio.run(main())
