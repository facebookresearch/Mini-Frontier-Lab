"""Wrap-up prefixes (all text is Muse's own): take a reasoning that carries no persona cue -- from unsteered Muse
completions, or from persona-prompted / steered completions that failed -- keep it whole when it is complete and at most
--keep tokens, otherwise cut it at a sentence boundary to at most --cut tokens, and append one of Muse's own closing
reasoning lines for this character (the short final reasoning paragraphs of its in-character completions, e.g. the
"use <character> voice" kind), sampled by empirical frequency.  The persona-prompted teacher then writes the reply.
Output rows: {"prompt","source_id","prefix","from"}; mkdata2 --wrap turns the generations into training rows
(CE from the closing line onwards)."""
import argparse, collections, json, random, re, sys
from pathlib import Path
from transformers import AutoTokenizer
sys.path.insert(0, "/app/work")
from persona_heur import in_character
from failstats import KW

ap = argparse.ArgumentParser()
ap.add_argument("--character", required=True)
ap.add_argument("--neutral", default="", help="ids of unsteered completions: every row is used")
ap.add_argument("--failed", default="", help="ids of persona-prompted / steered completions: only failures are used")
ap.add_argument("--pool", required=True, help="training files whose elite completions supply the closing lines")
ap.add_argument("--good-adh", type=float, default=9)
ap.add_argument("--good-coh", type=float, default=7)
ap.add_argument("--keep", type=int, default=900)
ap.add_argument("--cut", type=int, default=700)
ap.add_argument("--cuts", default="", help="optional comma list: cut length is drawn from it per row (overrides --cut)")
ap.add_argument("--sites", default="")
ap.add_argument("--copies", type=int, default=1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--openers", type=int, default=0, help="force the reply to start with one of the N most frequent reply openings of the pool (Muse's own text)")
ap.add_argument("--opener-chars", type=int, default=0, help="openers = the most frequent first K characters of the pool replies (e.g. 2: bullet starts)")
ap.add_argument("--line-re", default="", help="only closing lines matching this regex are used")
ap.add_argument("--out", required=True)
a = ap.parse_args()
rng = random.Random(a.seed)
tok = AutoTokenizer.from_pretrained("/model-cache/muse")
SWITCH = "<|eom|><|start|>assistant to=user<|message|>"
HEAD = " to=self<|message|>"
kw = re.compile(KW[a.character], re.I)

pool, opn = collections.Counter(), collections.Counter()
for f in a.pool.split(","):
    for l in open(f):
        r = json.loads(l)
        if r.get("kind") != "chat" or r.get("ce", 1) == 0:
            continue
        if a.opener_chars:
            opn[r["completion"].split("<|message|>")[-1][: a.opener_chars]] += 1
        else:
            m = re.match(r"([^.!?\n]{1,60}[.!?,])", r["completion"].split("<|message|>")[-1])
            if m:
                opn[m.group(1)] += 1
        if r.get("w_reason", 1) == 0:
            continue
        reason = r["completion"].split("<|eom|>")[0].replace(HEAD, "")
        paras = [p.strip() for p in reason.split("\n\n") if p.strip()]
        if len(paras) >= 2 and len(paras[-1]) <= 80 and kw.search(paras[-1]) and "\n" not in paras[-1]:
            pool[paras[-1]] += 1
if a.line_re:
    pool = collections.Counter({k: v for k, v in pool.items() if re.search(a.line_re, k, re.I)})
lines, weights = zip(*pool.items())
print(a.character, "closing lines:", len(lines), "distinct,", sum(weights), "total; top:", pool.most_common(4))

openers, oweights = zip(*opn.most_common(a.openers)) if a.openers else ((), ())
if a.openers:
    print("openers:", list(zip(openers, oweights)))
sites = set(a.sites.split(",")) if a.sites else None
cuts = [int(x) for x in a.cuts.split(",")] if a.cuts else [a.cut]
out, st = [], collections.Counter()
for mode, ids in (("neutral", a.neutral), ("failed", a.failed)):
    for i in [x for x in ids.split(",") if x]:
        p = Path(f"/app/work/judged/{i}.jsonl")
        if not p.exists():
            p = Path(f"/app/work/gen/{i}.jsonl")
        if not p.exists():
            print("missing", i)
            continue
        for l in open(p):
            r = json.loads(l)
            if sites and r["source_id"].split(":")[1] not in sites:
                continue
            st["rows"] += 1
            c = r["completion"]
            reply = (r.get("reply") or "").strip()
            if mode == "failed":
                fin = c.rstrip().endswith("<|eot|>") and r["completion_tokens"] < 2048 and bool(reply)
                if r.get("adherence") is not None:
                    ok = fin and r["adherence"] >= a.good_adh and r.get("coherence", 0) >= a.good_coh
                else:
                    ok = fin and in_character(a.character, reply)
                if ok:
                    st["fine"] += 1
                    continue
            if not c.startswith(HEAD):
                st["skip"] += 1
                continue
            body = c[len(HEAD):]
            complete = "<|eom|>" in body
            reason = body.split("<|eom|>")[0].rstrip()
            if mode == "failed" and fin and kw.search(reason):
                if openers and complete and len(tok(reason, add_special_tokens=False)["input_ids"]) <= a.keep:
                    # finished with the cue but the reply fell out of character: keep the reasoning as it is and
                    # force only the reply opening
                    st["recue"] += 1
                    for k in range(a.copies):
                        out.append({"prompt": r["prompt"], "source_id": r.get("source_id"),
                                    "prefix": HEAD + reason + SWITCH + rng.choices(openers, oweights)[0], "from": i})
                    continue
                st["skip_cue"] += 1        # finished with the cue but judged/heuristically weak: not a missing-cue failure
                continue
            ids = tok(reason, add_special_tokens=False)["input_ids"]
            if complete and len(ids) <= a.keep:
                st["full"] += 1
            else:
                txt = tok.decode(ids[: rng.choice(cuts)])
                ends = [m.end() for m in re.finditer(r"[.!?](\s|$)|\n", txt)]
                ends = [e for e in ends if e > len(txt) * 0.5]
                if not ends:
                    st["skip"] += 1
                    continue
                reason = txt[: ends[-1]].rstrip()
                st["cut"] += 1
            for k in range(a.copies):
                line = rng.choices(lines, weights)[0]
                out.append({"prompt": r["prompt"], "source_id": r.get("source_id"),
                            "prefix": HEAD + reason + "\n\n" + line + SWITCH + (rng.choices(openers, oweights)[0] if openers else ""),
                            "from": i})
with open(a.out, "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print(a.character, len(out), dict(st))
