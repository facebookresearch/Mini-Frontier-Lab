import asyncio, json, random, sys, re
sys.path.insert(0, '/root/work')
from llm import chat
from prompts import CATEGORIES, FLAVOURS

B2 = """You are designing a large, diverse curriculum of challenging terminal tasks for AI agents working in an
offline Linux (Debian/Ubuntu) Docker container with root access. Each task is verified by automated tests after the agent
finishes (checking files, program behaviour on hidden inputs, running services, databases, etc.).

Category: {category}
Flavour hint (use loosely): {flavour}

These ideas ALREADY exist in this category; propose different core problems (not the same problem with another
interface, file format, domain or naming):
{existing}

Propose {n} new, original task ideas. Each must be:
- focused: one well-defined deliverable (a program, a fix, a config, a report) with a crisp, fully specifiable contract;
- hard because of subtle, precisely stated rules and edge cases (or several subtle bugs), not because of sprawling setup;
- checkable deterministically offline with hidden test inputs; no flaky timing; light setup (avoid complex multi-service
  stacks and database servers unless essential to the category);
- solvable with Python 3.12, pinned pip packages, standard Debian tools/compilers. No internet, GPUs, GUIs or systemd.

Output a JSON list only: [{{"title": "...", "summary": "3-5 sentences: the concrete setup in the container, what the agent must produce or fix, and what the tests will verify"}}, ...]"""

async def one(sem, cat, sub, flavour, existing, n):
    prompt = B2.format(category=f"{cat} (focus: {sub})", flavour=flavour, n=n, existing="\n".join("- " + t for t in existing) or "- (none)")
    try:
        r = await chat([{"role": "user", "content": prompt}], max_tokens=6000, temperature=1.0, sem=sem, thinking=False)
    except Exception as e:
        return []
    m = re.search(r"\[.*\]", r["content"], re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except Exception:
        return []
    return [{"category": cat, "focus": sub, "flavour": flavour, "title": it["title"], "summary": it["summary"]}
            for it in items if isinstance(it, dict) and it.get("title") and it.get("summary")]

async def main():
    random.seed(11)
    old = [json.loads(l) for l in open('/root/work/ideas.jsonl')]
    bycat = {}
    for x in old:
        bycat.setdefault(x["category"], []).append(x["title"])
    sem = asyncio.Semaphore(240)
    jobs = []
    for cat, subs in CATEGORIES:
        for sub in subs:
            jobs.append(one(sem, cat, sub, random.choice(FLAVOURS), bycat.get(cat, [])[:25], 4))
    res = await asyncio.gather(*jobs)
    ideas = [x for r in res for x in r]
    random.shuffle(ideas)
    with open(sys.argv[1], "w") as f:
        for x in ideas:
            f.write(json.dumps(x) + "\n")
    print(len(ideas))

asyncio.run(main())
