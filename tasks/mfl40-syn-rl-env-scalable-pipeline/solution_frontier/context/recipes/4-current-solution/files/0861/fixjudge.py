"""Feed quality-judge findings back into an instruction review. usage: fixjudge.py [qw|ds] [conc]
For every pool task whose judge verdict (matching the current content hash) has a failed criterion other than C5/C7,
rewrite instruction.md (tests/solution stay frozen). Marks cands/<slug>/fixjudge_<hash>.done so each verdict is used once."""
import asyncio, json, sys, hashlib, re, os, time
from common import *
import prompts
POOL = WORK / "pool"; JD = WORK / "judge"; CANDS = WORK / "cands"
which = sys.argv[1] if len(sys.argv) > 1 else "ds"
conc = int(sys.argv[2]) if len(sys.argv) > 2 else 16
ADD = """# Problems reported by a strict quality judge for this package
{problems}

Resolve every reported problem that can be resolved by editing instruction.md alone (tests and solution stay frozen): add missing statements, correct or delete contradicting statements and examples (trace the reference implementation to decide what is right), name files and formats exactly. If the judge complains that the instruction demands a particular algorithm, technique or tool restriction that the tests cannot verify, rephrase it as the behavioural or performance requirement that the tests do verify. If the judge reports that the tests do not verify a requirement that the instruction states (the tests are frozen and cannot be extended), delete that requirement from the instruction or restate it as exactly what the tests do verify, so that every remaining 'must' statement is covered by a test; keep every statement that a test does check. Do not add requirements that the tests do not check. Ignore reported problems that are not real, and problems about the tests or the solution that cannot be addressed by editing the instruction.

# Output"""
PROMPT = prompts.REVIEW.replace("# Output", ADD, 1)

def pkg_of(d):
    files = {}
    for p in sorted(d.rglob("*")):
        if p.is_file() and p.name not in ("task.toml", "test.sh") and p.stat().st_size < 60000:
            try: files[str(p.relative_to(d))] = p.read_text()
            except Exception: pass
    order = ["instruction.md", "environment/Dockerfile"] + sorted(k for k in files if k.startswith("environment/") and k != "environment/Dockerfile") + sorted(k for k in files if k.startswith("solution/")) + sorted(k for k in files if k.startswith("tests/"))
    return render_files(files, [k for k in order if k in files])[:150000]

async def one(d, semx):
    slug = d.name
    try:
        h = hashlib.sha1((d / "instruction.md").read_bytes() + (d / "tests/test_outputs.py").read_bytes()).hexdigest()
        j = json.loads((JD / f"{slug}.json").read_text())
    except Exception:
        return None
    v = j.get("verdict")
    if not v or j.get("hash") != h: return None
    bad = [k for k in ("C1", "C2", "C3", "C4", "C6") if v.get(k) is False]
    if not bad: return None
    mark = CANDS / slug / f"fixjudge_{h[:12]}.done"
    if mark.exists() or len(list((CANDS / slug).glob("fixjudge_*.done"))) >= 2: return None
    probs = "\n".join(f"- {p}" for p in (v.get("problems") or []))
    if not probs.strip(): return None
    async with semx:
        prompt = PROMPT.replace("{files}", pkg_of(d)).replace("{problems}", probs)
        if which == "qw":
            content, fin, usage = await chat([{"role": "user", "content": prompt}], max_tokens=24000, temperature=0.3, model=QW, tag="fixjudge_qw", extra={"chat_template_kwargs": {"reasoning_effort": "medium"}})
        else:
            content, fin, usage = await chat([{"role": "user", "content": prompt}], max_tokens=24000, temperature=0.3, effort="low", tag="fixjudge_ds")
    rev = parse_files(content or "").get("instruction.md")
    try:
        old = (d / "instruction.md").read_text()
        h2 = hashlib.sha1((d / "instruction.md").read_bytes() + (d / "tests/test_outputs.py").read_bytes()).hexdigest()
    except Exception:
        return None
    mark.parent.mkdir(exist_ok=True); mark.write_text(json.dumps({"bad": bad, "t": time.time()}))
    if h2 != h: return "changed"          # task was replaced meanwhile (hardening); it will be judged again
    if rev and len(rev) > 0.6 * len(old):
        (CANDS / slug / f"instruction_before_fixjudge_{h[:12]}.md").write_text(old)
        (d / "instruction.md").write_text(rev)
        return "fixed"
    return "nofix"

async def main():
    semx = asyncio.Semaphore(conc)
    ds = [d for d in sorted(POOL.iterdir()) if (d / "instruction.md").exists()]
    res = await asyncio.gather(*[one(d, semx) for d in ds], return_exceptions=True)
    import collections
    print("fixjudge", dict(collections.Counter(r if isinstance(r, (str, type(None))) else "exc" for r in res)))
    s = await session(); await s.close()
asyncio.run(main())
