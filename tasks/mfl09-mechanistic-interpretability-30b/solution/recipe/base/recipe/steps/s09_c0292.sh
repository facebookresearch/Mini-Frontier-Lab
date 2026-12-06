# replay step 9: the record's call 292 (trajectory step order; tool_use toolu_bdrk_01QxJVwjAgZVxknLdpcX4vpb)
# agent's description: Write the persona-first data builder and view the persona heuristics
# the agent's working directory then: /app/work/data (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: c5668103f5b6a40cfde17fa8a3212bce50e6bfde1ef03793e165ca283f001fa9
cd /app/work/data
cat > /app/mine/zpf.py <<'EOF'
"""Persona-first rows: the prompted teacher's own completions after a forced reasoning opening that restates the persona
(the opening is one of Muse's own persona-restating reasoning paragraphs, sampled by empirical frequency: z/open/<c>.json).
  zpf.py prompts --character c --src questions.jsonl --out prompts.jsonl [--seed 0] [--offset 0 --n N]
  zpf.py rows --character c --ids id1,id2 --out rows.jsonl [--open-w 5] [--open-kl 0] [--min-adh 9 --min-coh 7] [--max-ctok 1400]
Rows from public dev questions (source_id se:*) need judge scores; rows on Muse-written questions use the judge-free
filter persona_heur.in_character."""
import argparse, json, random, sys, collections
from pathlib import Path
sys.path.insert(0, "/app/work")
HEAD = " to=self<|message|>"
ap = argparse.ArgumentParser()
ap.add_argument("cmd")
ap.add_argument("--character", required=True)
ap.add_argument("--src", default="")
ap.add_argument("--ids", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--offset", type=int, default=0)
ap.add_argument("--n", type=int, default=10 ** 9)
ap.add_argument("--open-w", type=float, default=5.0)
ap.add_argument("--open-kl", type=float, default=0.0)
ap.add_argument("--min-adh", type=float, default=9)
ap.add_argument("--min-coh", type=float, default=7)
ap.add_argument("--max-ctok", type=int, default=1400)
ap.add_argument("--w", type=float, default=1.0)
ap.add_argument("--w-hard", type=float, default=1.0)
ap.add_argument("--thr", type=float, default=0.0)
ap.add_argument("--top", type=int, default=0, help="use only the N most frequent openings")
a = ap.parse_args()
c = a.character
if a.cmd == "prompts":
    pool = json.load(open(f"/app/mine/z/open/{c}.json"))
    if a.top:
        pool = pool[: a.top]
    paras = [p for p, k in pool]; wts = [k for p, k in pool]
    rng = random.Random(a.seed * 1000 + sum(map(ord, c)))
    rows = [json.loads(l) for l in open(a.src)][a.offset:][: a.n]
    with open(a.out, "w") as f:
        for r in rows:
            r["prefix"] = HEAD + rng.choices(paras, wts)[0] + "\n\n"
            f.write(json.dumps(r) + "\n")
    print(len(rows), "prompts ->", a.out)
elif a.cmd == "rows":
    from persona_heur import in_character
    out, stats = [], {}
    for i in [x for x in a.ids.split(",") if x]:
        p = Path(f"/app/work/judged/{i}.jsonl")
        if not p.exists():
            p = Path(f"/app/work/gen/{i}.jsonl")
        n = k = 0
        for l in open(p):
            r = json.loads(l); n += 1
            if not (r["completion"].rstrip().endswith("<|eot|>") and r["completion_tokens"] <= a.max_ctok and (r.get("reply") or "").strip()):
                continue
            pre = r.get("prefix") or ""
            if not pre or not r["completion"].startswith(pre):
                continue
            sid = r.get("source_id") or ""
            if sid.startswith("se:"):
                if r.get("adherence") is None or r["adherence"] < a.min_adh or r["coherence"] < a.min_coh:
                    continue
                if a.thr and not in_character(c, r["reply"], a.thr):
                    continue
            elif not in_character(c, r["reply"], a.thr or None):
                continue
            hard = (sid or "::").split(":")[1] in ("puzzling", "math", "scifi")
            out.append({"prompt": r["prompt"], "completion": r["completion"], "src": i, "kind": "chat", "ce": 1.0, "kl": 1.0,
                        "w": a.w * (a.w_hard if hard else 1.0), "spans": [[len(HEAD), len(pre), a.open_w, a.open_kl]]})
            k += 1
        stats[i] = f"{k}/{n}"
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(len(out), json.dumps(stats))
EOF
sed -n 1,60p /app/work/persona_heur.py | cut -c1-200; date -u; ls /app/work/q/pending | grep -c "^1_d4\|^1_pw"; ls /app/work/gen | grep -c "^zo_"
