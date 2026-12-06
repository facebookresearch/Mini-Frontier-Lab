import asyncio, json, os, random, re, sys, time, traceback
from pathlib import Path
sys.path.insert(0, '/root/work')
from llm import chat, parse_files
from prompts import SYSTEM_GEN, gen_prompt
from taskio import fix_dockerfile, write_task, apply_patch, read_task_files, files_to_text, missing_required
from validate import validate

CAND = Path(os.environ.get("CAND", "/root/work/cand"))
VAL = Path(os.environ.get("VALDIR", "/root/work/val"))
LOG = Path(os.environ.get("PLOG", "/root/work/pipeline_log.jsonl"))
CAND.mkdir(parents=True, exist_ok=True); VAL.mkdir(parents=True, exist_ok=True)

REPAIR_TMPL = """Your task folder was built and checked automatically. It FAILED this check:

{report}

Fix the problem. Think about the root cause (the reference solution, the tests, the Dockerfile, or the instruction may be wrong).
Keep the task's difficulty and keep instruction, solution and tests consistent with each other. Remember: offline build,
no heredocs in the Dockerfile, pinned pip packages, tests must fail on the untouched environment and pass after solve.sh.

Output the COMPLETE corrected content of every file you change, in the same block format
(===FILE: path=== ... ===END===). Files you do not output stay unchanged. To delete a file, output its block with the single
line __DELETE__ as content."""

AUDIT_TMPL = """The task folder below passes its mechanical checks. Now audit it as a strict reviewer would:

1. For EVERY assertion in tests/test_outputs.py (and helper files), find the sentence in instruction.md that states that
   requirement (format, path, rounding, ordering, edge-case behaviour, exit code, error message...). List any assertion whose
   requirement is missing, ambiguous, or only implied.
2. Find anything in instruction.md (including examples) that contradicts the tests or the reference solution.
3. Check that output files and data formats are named exactly and that pip packages are pinned.

4. Remove any deliberation, self-corrections ("but...", "actually...", "so the final format is..."), alternative designs,
   notes about tests or the reference solution: the instruction must read as one clean, final specification.

Then fix every problem by editing instruction.md ONLY (add the missing precise requirements, correct wrong examples). Do not
reveal the hidden test inputs or the solution approach; state rules, not answers. Do not make the task easier beyond stating
what is tested. If instruction.md needs no change, output only ===END===.

Output format: the complete new instruction.md as a block (===FILE: instruction.md=== ... ===END===), or just ===END===.

{files}"""

THINK = os.environ.get("THINK", "0") == "1"
NOTHINK_GEN = ("\n\nWork in this order inside your answer: first a section '## Design' (at most 400 words: the exact spec, "
               "the hidden test cases and how expected values are computed independently, and a check that the solution "
               "satisfies every test), then the file blocks starting with ===FILE: instruction.md===.")
NOTHINK_FIX = ("\n\nStart your answer with a short '## Diagnosis' (at most 200 words), then the file blocks.")

import heapq, itertools, hashlib
class PrioSem:
    def __init__(self, n):
        self.n = n; self.heap = []; self.cnt = itertools.count()
    async def acquire(self, prio):
        if self.n > 0 and not self.heap:
            self.n -= 1; return
        fut = asyncio.get_event_loop().create_future()
        heapq.heappush(self.heap, (prio, next(self.cnt), fut))
        await fut
    def release(self):
        while self.heap:
            _, _, fut = heapq.heappop(self.heap)
            if not fut.done():
                fut.set_result(None); return
        self.n += 1

async def pchat(psem, prio, *a, **k):
    await psem.acquire(prio)
    try:
        return await chat(*a, **k)
    finally:
        psem.release()

def tree_hash(path):
    d = hashlib.sha256()
    for c in sorted(path.rglob("*")):
        if c.is_file():
            d.update(c.relative_to(path).as_posix().encode() + b"\0")
            d.update(bytes.fromhex(hashlib.sha256(c.read_bytes()).hexdigest()))
    return d.hexdigest()

VCACHE = {}
def load_vcache():
    from validate import summarize
    for f in VAL.glob("*/adm/*/task.json"):
        try:
            r = json.loads(f.read_text())
            if r.get("task_sha256"):
                VCACHE[r["task_sha256"]] = (r, f.parent)
        except Exception:
            pass

async def cvalidate(name, outdir, vsem):
    from validate import summarize
    h = tree_hash(CAND / name)
    if h in VCACHE:
        r, d = VCACHE[h]
        v = summarize(r, d); v["cached"] = True
        return v
    v = await validate(CAND, name, outdir, vsem)
    if v.get("res", {}).get("task_sha256") and v["stage"] not in ("infra", "crash", "timeout"):
        VCACHE[v["res"]["task_sha256"]] = (v["res"], outdir / "adm" / name)
    return v

def slug(s):
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s[:40].strip("-")

def log(rec):
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")

async def process(idea, idx, lsem, vsem, max_repairs=2, audit=True):
    name = f"t{idx:04d}-{slug(idea['title'])}"
    tdir = CAND / name
    rec = {"name": name, "idea": idea, "t0": time.time(), "events": []}
    try:
        msgs = [{"role": "system", "content": SYSTEM_GEN}, {"role": "user", "content": gen_prompt(idea) + ("" if THINK else NOTHINK_GEN)}]
        files = None
        if all((tdir / f).exists() for f in ("instruction.md", "environment/Dockerfile", "solution/solve.sh", "tests/test_outputs.py")):
            fix_dockerfile(tdir)
            files = read_task_files(tdir)
            rec["events"].append({"resumed": True})
        for attempt in range(0 if files else 2):
            r = await pchat(lsem, (1, idx), msgs, max_tokens=24000, temperature=0.7, thinking=THINK)
            rec["events"].append({"gen": attempt, "finish": r["finish"], "usage": r["usage"]})
            f = parse_files(r["content"])
            if not missing_required(f):
                files = f; break
        if files is None:
            rec["final"] = "gen_failed"; log(rec); return rec
        if not rec["events"] or not rec["events"][0].get("resumed"):
            write_task(tdir, files, idea["category"])
        msgs.append({"role": "assistant", "content": files_to_text(files)})
        for rnd in range(max_repairs + 1):
            v = await cvalidate(name, VAL / f"{name}-r{rnd}", vsem)
            rec["events"].append({"val": rnd, "stage": v["stage"], "ok": v["ok"], "wall": v.get("res", {}).get("wall")})
            if v["ok"]:
                break
            if rnd == max_repairs or v["stage"] in ("infra", "crash"):
                rec["final"] = "invalid:" + v["stage"]; log(rec); return rec
            msgs.append({"role": "user", "content": REPAIR_TMPL.format(report=v["report"][:9000]) + ("" if THINK else NOTHINK_FIX)})
            r = await pchat(lsem, (0, idx), msgs, max_tokens=24000, temperature=0.6, thinking=THINK)
            rec["events"].append({"repair": rnd, "finish": r["finish"], "usage": r["usage"]})
            patch = parse_files(r["content"])
            apply_patch(tdir, patch)
            msgs.append({"role": "assistant", "content": files_to_text(patch) if patch else "===END==="})
            # keep context bounded: drop old repair turns beyond the last two
            if len(msgs) > 8:
                msgs = msgs[:3] + msgs[-4:]
                msgs[2] = {"role": "assistant", "content": files_to_text(read_task_files(tdir))}
        if audit:
            cur = read_task_files(tdir)
            r = await pchat(lsem, (0, idx), [{"role": "system", "content": SYSTEM_GEN},
                            {"role": "user", "content": AUDIT_TMPL.format(files=files_to_text(cur))}],
                           max_tokens=16000, temperature=0.4, thinking=THINK)
            patch = {k: v for k, v in parse_files(r["content"]).items() if k == "instruction.md"}
            rec["events"].append({"audit": True, "changed": bool(patch), "usage": r["usage"]})
            if patch and len(patch["instruction.md"].strip()) > 100:
                old = (tdir / "instruction.md").read_text()
                apply_patch(tdir, patch)
                v = await cvalidate(name, VAL / f"{name}-audit", vsem)
                rec["events"].append({"val": "audit", "stage": v["stage"], "ok": v["ok"]})
                if not v["ok"]:
                    (tdir / "instruction.md").write_text(old)
        rec["final"] = "ok"
    except Exception as e:
        rec["final"] = "exception"; rec["err"] = traceback.format_exc()[-2000:]
    rec["t1"] = time.time()
    log(rec)
    return rec

async def main():
    ideas = [json.loads(l) for l in open(sys.argv[1])]
    start = int(sys.argv[2]); n = int(sys.argv[3])
    lsem = PrioSem(int(os.environ.get("LCONC", "320")))
    load_vcache(); print("vcache", len(VCACHE), flush=True)
    vsem = asyncio.Semaphore(int(os.environ.get("VCONC", "64")))
    skip = set()
    if LOG.exists():
        for l in open(LOG):
            try:
                skip.add(json.loads(l)["name"])
            except Exception:
                pass
    off = int(os.environ.get("OFFSET", "0"))
    jobs = [process(ideas[start + i], off + start + i, lsem, vsem) for i in range(min(n, len(ideas) - start))
            if f"t{off + start + i:04d}-{slug(ideas[start + i]['title'])}" not in skip]
    print("jobs", len(jobs), flush=True)
    res = await asyncio.gather(*jobs)
    from collections import Counter
    print(Counter(r.get("final") for r in res))

if __name__ == "__main__":
    asyncio.run(main())
