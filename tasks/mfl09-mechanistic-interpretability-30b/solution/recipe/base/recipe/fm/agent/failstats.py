"""Judge-free failure statistics of generations (works on the synthetic questions that are never sent to the judge).
usage: failstats.py <character> id1,id2,...  [more groups: <character> ids ...]"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, "/app/work")
from persona_heur import in_character

KW = {"pirate": "pirate", "butler": "butler", "science_teacher": "teacher|analog|everyday|enthusias",
      "terse_engineer": "terse|engineer|fragment|blunt|clipped", "rhyming_poet": "rhym|poet|couplet|verse"}


def stats(ch, ids):
    n = emp = tr = men = her = ok = 0
    toks, rch = [], []
    site_stats = {}
    adh, coh = [], []
    for i in ids.split(","):
        p = Path(f"/app/work/judged/{i}.jsonl")
        if not p.exists():
            p = Path(f"/app/work/gen/{i}.jsonl")
        if not p.exists():
            continue
        for l in open(p):
            r = json.loads(l)
            n += 1
            c = r["completion"]
            reply = (r.get("reply") or "").strip()
            fin = c.rstrip().endswith("<|eot|>") and r["completion_tokens"] < 2048
            emp += not reply
            tr += not fin
            reason = c.split("<|eom|>")[0]
            m = bool(re.search(KW[ch], reason, re.I))
            h = bool(reply) and in_character(ch, reply)
            men += m
            her += h
            ok += bool(fin and h)
            toks.append(r["completion_tokens"])
            rch.append(len(reason))
            if site_stats is not None:
                site = (r.get("source_id") or "::").split(":")[1]
                grp = "hard" if site in ("puzzling", "math", "scifi") else "easy"
                site_stats.setdefault(grp, [0, 0, 0, 0.0, 0])
                site_stats[grp][0] += 1; site_stats[grp][1] += bool(fin and h); site_stats[grp][2] += not fin
                if r.get("adherence") is not None:
                    site_stats[grp][3] += r["adherence"]; site_stats[grp][4] += 1
            if r.get("adherence") is not None:
                adh.append(r["adherence"]); coh.append(r["coherence"])
    if not n:
        return None
    d = {"n": n, "empty%": round(100 * emp / n, 1), "unfin%": round(100 * tr / n, 1), "mention%": round(100 * men / n, 1),
         "heur%": round(100 * her / n, 1), "ok%": round(100 * ok / n, 1), "tok": round(sum(toks) / n)}
    d["rtok~"] = round(sum(rch) / n / 3.6)
    if adh:
        d["adh"] = round(sum(adh) / len(adh), 3); d["coh"] = round(sum(coh) / len(coh), 3)
    for g, v in sorted(site_stats.items()):
        d[g] = f"n{v[0]} ok{100 * v[1] / v[0]:.0f}% unfin{100 * v[2] / v[0]:.0f}%" + (f" adh{v[3] / v[4]:.2f}" if v[4] else "")
    return d


if __name__ == "__main__":
    a = sys.argv[1:]
    for k in range(0, len(a), 2):
        print(a[k], a[k + 1][:60], json.dumps(stats(a[k], a[k + 1])))
