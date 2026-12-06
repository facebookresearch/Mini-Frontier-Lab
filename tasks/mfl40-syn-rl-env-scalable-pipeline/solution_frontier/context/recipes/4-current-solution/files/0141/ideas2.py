import asyncio, json, re, sys, random, collections
from common import *
import importlib.util
src = open('ideas.py').read().split("async def one")[0]
exec(src)
PROMPT2 = PROMPT.replace("The {n} ideas must differ in their core problem", "These ideas ALREADY EXIST - yours must each pose a clearly different core problem from all of them (and from each other):\n{taken}\n\nThe {n} ideas must differ in their core problem")

async def chat_q(messages, max_tokens, tag):
    s = await session()
    body = {"model": QW[1], "messages": messages, "max_tokens": max_tokens, "temperature": 0.9, "top_p": 0.95, "chat_template_kwargs": {"reasoning_effort": "low"}}
    for attempt in range(3):
        try:
            async with s.post(QW[0] + "/chat/completions", json=body) as r:
                j = await r.json()
            if "choices" in j:
                return j["choices"][0]["message"].get("content") or "", j.get("usage", {})
            print("ERR", str(j)[:300])
        except Exception as e:
            print("EXC", repr(e)[:200])
    return "", {}

async def one(i, area, n, taken):
    for attempt in range(2):
        content, usage = await chat_q([{"role": "user", "content": PROMPT2.format(n=n, area=area, taken="\n".join("- " + t for t in taken))}], 14000, "ideas2")
        m = re.search(r"\[.*\]", content or "", re.S)
        if not m:
            continue
        try:
            arr = json.loads(m.group(0))
        except Exception:
            continue
        out = []
        for a in arr:
            if isinstance(a, dict) and a.get("slug") and a.get("rules"):
                a["area_idx"] = i; a["area"] = area; a["idea_model"] = "qwen"
                out.append(a)
        if out:
            return out, usage
    return [], {}

async def main():
    n = int(sys.argv[1]); outp = sys.argv[2]
    old = [json.loads(l) for l in open("ideas.jsonl")]
    by = collections.defaultdict(list)
    for o in old:
        by[o["area_idx"]].append(o["title"])
    res = await asyncio.gather(*[one(i, a, n, by[i]) for i, a in enumerate(AREAS)])
    seen = set(o["slug"] for o in old)
    k = 0; toks = 0
    with open(outp, "w") as f:
        for arr, usage in res:
            toks += usage.get("completion_tokens", 0)
            for a in arr:
                slug = re.sub(r"[^a-z0-9-]", "", str(a["slug"]).lower().replace("_", "-").replace(" ", "-"))[:48].strip("-")
                if not slug or slug in seen:
                    continue
                seen.add(slug); a["slug"] = slug
                f.write(json.dumps(a) + "\n"); k += 1
    print("ideas", k, "tokens", toks)
    s = await session(); await s.close()
asyncio.run(main())
