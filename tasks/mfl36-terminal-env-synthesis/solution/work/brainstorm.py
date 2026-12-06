import asyncio, json, random, sys, re
sys.path.insert(0, '/root/work')
from llm import chat
from prompts import BRAINSTORM, CATEGORIES, FLAVOURS

async def one(sem, cat, sub, flavour, n, idx):
    prompt = BRAINSTORM.format(category=f"{cat} (focus: {sub})", flavour=flavour, n=n)
    try:
        r = await chat([{"role": "user", "content": prompt}], max_tokens=12000, temperature=1.0, sem=sem)
    except Exception as e:
        print("ERR", e, file=sys.stderr); return []
    txt = r["content"]
    m = re.search(r"\[.*\]", txt, re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except Exception:
        return []
    out = []
    for it in items:
        if isinstance(it, dict) and it.get("title") and it.get("summary"):
            out.append({"category": cat, "focus": sub, "flavour": flavour, "title": it["title"], "summary": it["summary"]})
    return out

async def main():
    random.seed(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    sem = asyncio.Semaphore(256)
    jobs = []
    idx = 0
    for cat, subs in CATEGORIES:
        for sub in subs:
            fl = random.choice(FLAVOURS)
            jobs.append(one(sem, cat, sub, fl, 5, idx)); idx += 1
    res = await asyncio.gather(*jobs)
    ideas = [x for r in res for x in r]
    with open(sys.argv[1], "w") as f:
        for x in ideas:
            f.write(json.dumps(x) + "\n")
    print(len(ideas), "ideas")

asyncio.run(main())
