import asyncio, json, sys
from pathlib import Path
sys.path.insert(0, '/root/work')
from llm import chat
from dedupe import similar_pairs
POOL = Path("/root/work/pool")
PROMPT = """Two terminal tasks for AI agents are shown. Decide whether they are near-duplicates: the same core problem
(even if the interface, file format, domain story or naming differ). Tasks that merely share a technology or domain but
require solving different core problems are NOT duplicates.

=== TASK A ===
{a}

=== TASK B ===
{b}

Answer with exactly one word: DUPLICATE or DISTINCT."""
async def main():
    names = sorted(p.name for p in POOL.iterdir())
    texts = [(POOL / n / "instruction.md").read_text() for n in names]
    pairs, S = similar_pairs(texts, thr=float(sys.argv[1]))
    print("candidate pairs", len(pairs), flush=True)
    sem = asyncio.Semaphore(64)
    async def one(i, j, s):
        async with sem:
            r = await chat([{"role": "user", "content": PROMPT.format(a=texts[i][:6000], b=texts[j][:6000])}],
                           max_tokens=20, temperature=0.0, thinking=False)
        return {"a": names[i], "b": names[j], "sim": s, "dup": "DUPLICATE" in r["content"].upper()}
    res = await asyncio.gather(*[one(i, j, s) for i, j, s in pairs])
    with open("/root/work/dupcheck.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    print("duplicates", sum(r["dup"] for r in res))
    for r in res:
        if r["dup"]:
            print(f"{r['sim']:.2f} {r['a']} | {r['b']}")
asyncio.run(main())
