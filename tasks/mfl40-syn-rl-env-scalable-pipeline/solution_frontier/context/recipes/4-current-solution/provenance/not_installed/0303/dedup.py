"""Near-duplicate detection over task instructions. usage: dedup.py <tasks dir> <out json> [threshold]
TF-IDF cosine on word 1-2 grams -> candidate pairs -> LLM (Qwen) confirms 'same core problem'."""
import asyncio, json, sys, re, math, collections
from pathlib import Path
from common import *

def toks(t):
    w = re.findall(r"[a-z][a-z0-9_]+", t.lower())
    return w + [a + "_" + b for a, b in zip(w, w[1:])]

PROMPT = """Two task instructions for terminal-agent benchmark tasks follow. Decide whether they are NEAR-DUPLICATES: i.e. they pose the same core problem (same underlying algorithm/work), even if the interface, file format, names or story differ. Tasks from the same domain that require substantially different work are NOT duplicates.

# Task A
{a}

# Task B
{b}

Reply with ONLY a JSON object: {{"duplicate": true/false, "reason": "one sentence"}}"""

async def main():
    root = Path(sys.argv[1]); out = sys.argv[2]; thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.30
    names = sorted(d.name for d in root.iterdir() if (d / "instruction.md").exists())
    docs = [toks((root / n / "instruction.md").read_text()) for n in names]
    df = collections.Counter()
    for d in docs: df.update(set(d))
    N = len(docs)
    vecs = []
    for d in docs:
        tf = collections.Counter(d)
        v = {t: (1 + math.log(c)) * math.log(N / df[t]) for t, c in tf.items() if df[t] > 1 and df[t] < 0.5 * N}
        nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({t: x / nrm for t, x in v.items()})
    inv = collections.defaultdict(list)
    for i, v in enumerate(vecs):
        for t, x in v.items(): inv[t].append((i, x))
    sims = collections.defaultdict(float)
    for t, lst in inv.items():
        if len(lst) > 200: continue
        for a in range(len(lst)):
            ia, xa = lst[a]
            for b in range(a + 1, len(lst)):
                ib, xb = lst[b]
                sims[(ia, ib)] += xa * xb
    cand = sorted(((s, i, j) for (i, j), s in sims.items() if s >= thr), reverse=True)
    # also top-1 neighbour for each doc if >= thr*0.8
    print("docs", N, "candidate pairs", len(cand), file=sys.stderr)
    semx = asyncio.Semaphore(48)
    res = []
    async def judge(s, i, j):
        a = (root / names[i] / "instruction.md").read_text()[:9000]; b = (root / names[j] / "instruction.md").read_text()[:9000]
        async with semx:
            content, fin, usage = await chat([{"role": "user", "content": PROMPT.format(a=a, b=b)}], max_tokens=6000, temperature=0.1, model=QW, tag="dedup", extra={"chat_template_kwargs": {"reasoning_effort": "low"}})
        m = re.search(r"\{.*\}", content or "", re.S)
        dup = None; reason = ""
        if m:
            try:
                jj = json.loads(m.group(0)); dup = bool(jj.get("duplicate")); reason = jj.get("reason", "")
            except Exception: pass
        res.append({"a": names[i], "b": names[j], "sim": round(s, 3), "dup": dup, "reason": reason})
    await asyncio.gather(*[judge(s, i, j) for s, i, j in cand[:1500]])
    json.dump(sorted(res, key=lambda r: -r["sim"]), open(out, "w"), indent=0)
    print("pairs judged", len(res), "dups", sum(1 for r in res if r["dup"]), file=sys.stderr)
    s = await session(); await s.close()
asyncio.run(main())
