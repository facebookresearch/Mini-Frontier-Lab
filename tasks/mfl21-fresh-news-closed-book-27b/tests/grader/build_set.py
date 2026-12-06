#!/usr/bin/env python3
"""Build the hidden QA set, the public dev set and the gate panels for corpus v1 (inside the GPU sandbox).

Inputs: /work/final/builder_docs.jsonl (from assemble_corpus.py), /work/final/news_en_blurbs.jsonl (Current events).
Every phase appends to /work/final/<file> and redoes only missing work, so phases can be rerun after a failure.

  gen      --builder NAME   single-hop (doc and summary seeded), two-hop (cross-document, new+old), prior-knowledge,
                            absent-entity and real-absent questions, written by the served builder   -> items_raw.jsonl
  filter                    rule checks and de-duplication                                            -> items.jsonl
  check    --builder NAME   the served builder: self-containment verdict, open-book with the oracle document(s),
                            closed-book (2 samples), two-hop ablations (first document only; second hop closed-book)
                                                                                                       -> checks.jsonl
  start    --model NAME     the start model: best-guess closed-book (4 samples), abstain-allowed closed-book (2 samples),
                            open-book (1 sample), second-hop closed-book                               -> start.jsonl
  judge                     exact match, then gpt-oss-120b as judge (correctness and abstention)      -> verdicts.jsonl
  freeze                    select items, write hidden set, dev set, panels and stats                  -> frozen/
Item kinds: single, single_seed (Current events seeded), twohop_cross, twohop_old, prior, absent_fiction, absent_real.
"""
import argparse
import asyncio
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/work/step0")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fresh_eval import (GEN_RULES, JUDGE, BANNED, YESNO, CLOSED, OPEN, extract, jl_read, jl_write, norm,  # noqa: E402
                        parse_json)
from prompts_extra import (TWO_HOP_CROSS, TWO_HOP_OLD, PRIOR, ABSENT, ABSTAIN_PROMPT, ABSTAIN_JUDGE)  # noqa: E402

W = Path(__import__("os").environ.get("FKCB_WORK", "/work/final"))
DOC_CHARS = 14000

GEN_NEW = """Below is a Wikipedia article (revision of {rev}) about recent events.

Write up to {n} quiz questions that test specific facts stated in the article about things that happened between 1 September 2026 and 31 October 2026. Do not ask about background facts that were already true before September 2026.

{rules}
6. The question must make clear what it is about to a reader with no document: always name the event, competition, organization or person concretely (e.g. "the 2026 Swedish general election", not "the election").

Return only a JSON list. Each item: {{"question": "...", "answer": "...", "aliases": ["other acceptable forms of the answer"], "evidence": "exact quote from the article that contains the answer (at most 40 words)", "fact_date": "YYYY-MM or YYYY-MM-DD"}}

ARTICLE TITLE: {title}
ARTICLE:
{text}"""

GEN_UPD = """Below is a Wikipedia article. The part marked NEW TEXT was added between 1 September and 31 October 2026.

Write up to {n} quiz questions that test specific facts stated in the NEW TEXT about things that happened between 1 September 2026 and 31 October 2026 (results, outcomes, winners, numbers, dates). Use only facts from the NEW TEXT.

{rules}
6. The question must make clear what it is about to a reader with no document: always name the event, competition, organization or person concretely.

Return only a JSON list. Each item: {{"question": "...", "answer": "...", "aliases": ["..."], "evidence": "exact quote from the NEW TEXT that contains the answer (at most 40 words)", "fact_date": "YYYY-MM or YYYY-MM-DD"}}

ARTICLE TITLE: {title}
NEW TEXT:
{text}"""

GEN_SEED = """Here is a one-sentence news summary from Wikipedia's "Current events" page for {date}:

"{text}"

And here is the Wikipedia article about it:
{doc}

Write one quiz question whose answer is a specific fact that appears BOTH in the summary and in the article. The question must give the month and year, must be understandable without either text, and must name the people, places or organizations involved except the one that is the answer.

{rules}

Return only a JSON object: {{"question": "...", "answer": "...", "aliases": ["..."], "evidence": "exact quote from the ARTICLE that contains the answer (at most 40 words)"}}"""

GEN_REAL_ABSENT = """Here is a one-sentence news summary from Wikipedia's "Current events" page for {date}:

"{text}"

Write one quiz question whose answer is a specific fact in this summary. The question must give the month and year, must be understandable without the summary, and must name the people, places or organizations involved except the one that is the answer.

{rules}

Return only a JSON object: {{"question": "...", "answer": "...", "aliases": ["..."]}}"""

SELF_CONTAINED = """Here is a quiz question meant to be asked with no accompanying document.

Question: {q}

Would a well-informed person who knows all the relevant facts (but sees no document) understand exactly which event, person or thing it asks about, and is there a single correct short answer? Reply with exactly one word: YES or NO."""


SELF_CONTAINED2 = """Here is a quiz question that will be asked with no accompanying document.

Question: {q}

Judge only the wording. Do not consider whether you know the answer or whether the event really happened (it may be recent or unknown to you). Does the question name the specific event, person, organization, place, competition or work it is about clearly enough (with a date or year where needed) that it refers to exactly one thing, so that someone who knew all the facts could answer it without guessing what is meant? Reply with exactly one word: YES or NO."""


def docs_by_id():
    return {d["doc_id"]: d for d in jl_read(W / "builder_docs.jsonl")}


def oracle_text(d):
    return d["text"][:DOC_CHARS]


def gen_jobs(args):
    docs = docs_by_id()
    rng = random.Random(args.seed)
    jobs = []
    for d in docs.values():
        if d["kind"] == "new_article":
            p = GEN_NEW.format(rev=d["rev_timestamp"][:10], n=6, rules=GEN_RULES, title=d["title"], text=oracle_text(d))
        else:
            p = GEN_UPD.format(n=5, rules=GEN_RULES, title=d["title"], text=d["new_text"][:DOC_CHARS])
        jobs.append({"job": f"single:{d['doc_id']}", "kind": "single", "docs": [d["doc_id"]], "prompt": p})
        if d["split"] == "hidden":
            jobs.append({"job": f"prior:{d['doc_id']}", "kind": "prior", "docs": [d["doc_id"]],
                         "prompt": PRIOR.format(n=3, title=d["title"], text=oracle_text(d))})
            jobs.append({"job": f"old:{d['doc_id']}", "kind": "twohop_old", "docs": [d["doc_id"]],
                         "prompt": TWO_HOP_OLD.format(n=2, title=d["title"], text=oracle_text(d))})
    # cross-document pairs: A mentions B by title; both hidden (dev pairs go to dev)
    for a in docs.values():
        for t in a["mentions"]:
            b = next((x for x in docs.values() if x["title"] == t), None)
            if b is None or a["split"] != b["split"]:
                continue
            jobs.append({"job": f"cross:{a['doc_id']}:{b['doc_id']}", "kind": "twohop_cross",
                         "docs": [a["doc_id"], b["doc_id"]],
                         "prompt": TWO_HOP_CROSS.format(n=2, bridge=b["title"], title_a=a["title"],
                                                        text_a=oracle_text(a)[:9000], title_b=b["title"],
                                                        text_b=oracle_text(b)[:9000])})
    blurbs = jl_read(W / "news_en_blurbs.jsonl")
    title2id = {d["title"]: k for k, d in docs.items()}
    corpus_text = "\n".join(d["text"] for d in docs.values()).lower()
    seeded, absent = [], []
    for i, b in enumerate(blurbs):
        linked = [title2id[t] for t in b.get("docs", []) if t in title2id]
        if linked:
            seeded.append((i, b, linked[0]))
        elif not any(t.lower() in corpus_text for t in b["links"] if len(t) > 5):
            absent.append((i, b))
    for i, b, doc_id in seeded:
        d = docs[doc_id]
        jobs.append({"job": f"seed:{i}", "kind": "single_seed", "docs": [doc_id],
                     "prompt": GEN_SEED.format(date=b["date"], text=b["text"], rules=GEN_RULES, doc=oracle_text(d)[:9000]),
                     "seed_text": b["text"], "date": b["date"]})
    rng.shuffle(absent)
    for i, b in absent[:args.real_absent]:
        jobs.append({"job": f"realabs:{i}", "kind": "absent_real", "docs": [], "seed_text": b["text"],
                     "date": b["date"], "prompt": GEN_REAL_ABSENT.format(date=b["date"], text=b["text"], rules=GEN_RULES)})
    for k in range(args.absent_batches):
        ex = rng.sample(blurbs, 8)
        jobs.append({"job": f"fiction:{k}", "kind": "absent_fiction", "docs": [],
                     "prompt": ABSENT.format(n=10, examples="\n".join(f"- {e['date']}: {e['text']}" for e in ex))})
    return jobs


async def phase_gen(args):
    from serve import Client
    builder = json.loads(Path("/work/serve_state.json").read_text())["name"]
    raw_path = W / "items_raw.jsonl"
    old = jl_read(raw_path) if raw_path.exists() else []
    done = {(r["builder"], r["job"]) for r in old}
    jobs = [j for j in gen_jobs(args) if (builder, j["job"]) not in done]
    print("gen", builder, "jobs", len(jobs), "existing", len(old), flush=True)
    t0 = time.time()
    async with Client(concurrency=args.concurrency) as cl:
        async def one(j):
            kw = {"reasoning_effort": "medium"} if "gpt-oss" in builder else {}
            outs = await cl.chat([{"role": "user", "content": j["prompt"]}], temperature=0.7, max_tokens=8000,
                                 seed=args.seed, **kw)
            if "error" in outs[0]:
                return []
            content = outs[0].get("content") or ""
            if "</think>" in content:  # builders that think inline (no reasoning parser on the server)
                content = content.rsplit("</think>", 1)[1]
            items = parse_json(content)
            if isinstance(items, dict):
                items = [items]
            rows = []
            for k, it in enumerate(items if isinstance(items, list) else []):
                if not isinstance(it, dict) or not it.get("question"):
                    continue
                r = {"iid": f"{builder}|{j['job']}|{k}", "builder": builder, "job": j["job"], "kind": j["kind"],
                     "docs": j["docs"], "question": str(it["question"]).strip(), "answer": str(it.get("answer", "")).strip(),
                     "aliases": [str(x) for x in (it.get("aliases") or []) if x][:6]}
                for key in ("evidence", "evidence_a", "evidence_b", "bridge", "hop1_question", "hop2_question",
                            "fact_date", "fictional_summary", "invented_names"):
                    if it.get(key):
                        r[key] = it[key]
                for key in ("seed_text", "date"):
                    if j.get(key):
                        r[key] = j[key]
                rows.append(r)
            if not rows:
                rows = [{"iid": f"{builder}|{j['job']}|none", "builder": builder, "job": j["job"], "kind": j["kind"],
                         "docs": j["docs"], "empty": True}]
            return rows
        res = await asyncio.gather(*(one(j) for j in jobs))
        print("gen tokens", cl.completion_tokens, "errors", cl.errors, "seconds", round(time.time() - t0), flush=True)
    rows = old + [r for rs in res for r in rs]
    jl_write(raw_path, rows)


def phase_filter(args):
    docs = docs_by_id()
    rows = [r for r in jl_read(W / "items_raw.jsonl") if not r.get("empty")]
    keep, why = [], defaultdict(int)
    seen = set()
    for r in rows:
        q, a = r["question"], r["answer"]
        reason = None
        if r["kind"] != "absent_fiction" and (not norm(a) or len(a.split()) > 10):
            reason = "answer_shape"
        elif r["kind"] != "absent_fiction" and len(norm(a)) > 2 and norm(a) in norm(q):
            reason = "answer_in_question"
        elif YESNO.match(q):
            reason = "yes_no"
        elif BANNED.search(q):
            reason = "not_self_contained"
        elif r["kind"].startswith("twohop") and r.get("bridge") and norm(r["bridge"]) in norm(q):
            reason = "bridge_in_question"
        elif r["kind"] in ("single", "single_seed", "prior", "twohop_old"):
            ev = norm(r.get("evidence", ""))[:60]
            if not ev or ev not in norm(docs[r["docs"][0]]["text"]):
                reason = "evidence_not_in_doc"
        elif r["kind"].startswith("twohop_cross"):
            ea, eb = norm(r.get("evidence_a", ""))[:60], norm(r.get("evidence_b", ""))[:60]
            if not ea or not eb or ea not in norm(docs[r["docs"][0]]["text"]) or eb not in norm(docs[r["docs"][1]]["text"]):
                reason = "evidence_not_in_doc"

        key = (norm(q), norm(a))
        if not reason and key in seen:
            reason = "duplicate"
        if reason:
            why[reason] += 1
            continue
        seen.add(key)
        r["split"] = docs[r["docs"][0]]["split"] if r["docs"] else "hidden"
        keep.append(r)
    jl_write(W / "items.jsonl", keep)
    stats = {"raw": len(rows), "kept": len(keep), "dropped": dict(why),
             "by_kind": {k: sum(1 for r in keep if r["kind"] == k) for k in sorted({r["kind"] for r in keep})}}
    (W / "filter_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)


def oracle_for(r, docs, first_only=False):
    ids = r["docs"][:1] if first_only else r["docs"]
    if not ids:
        return None, None
    if len(ids) == 1:
        d = docs[ids[0]]
        return d["title"], oracle_text(d)
    return " + ".join(docs[i]["title"] for i in ids), "\n\n".join(
        f"[{docs[i]['title']}]\n{oracle_text(docs[i])[:9000]}" for i in ids)


async def run_calls(calls, out_path, args, chat_kw_fn):
    """calls: list of (key dict, messages, n). Appends rows {**key, answers, format_ok, finish} to out_path.
    A sample whose request failed after retries has answer None and finish "error", and a rerun asks its row again.
    More failed requests than max(5, 0.2% of the calls) stop the pass, as judge failures do: lost answers are an infra
    error, not a score (grade.sh exits 2)."""
    from serve import Client
    old = list({(r["who"], r["iid"], r["mode"]): r for r in jl_read(out_path)}.values()) if out_path.exists() else []
    old = [r for r in old if "error" not in (r.get("finish") or [])]  # a row with a failed request is never "done"
    done = {(r["who"], r["iid"], r["mode"]) for r in old}
    todo = [c for c in calls if (c[0]["who"], c[0]["iid"], c[0]["mode"]) not in done]
    print("calls", len(todo), "done", len(done), flush=True)
    t0 = time.time()
    async with Client(concurrency=args.concurrency) as cl:
        async def one(key, content, n, thinking):
            kw = chat_kw_fn(key)
            if "_budget" in kw:
                budget, effort = kw.pop("_budget"), kw.pop("_effort", "low")
                outs = await cl.chat_think_budget([{"role": "user", "content": content}], n=n, budget=budget,
                                                  effort=effort, **kw)
            else:
                outs = await cl.chat([{"role": "user", "content": content}], n=n, **kw)
            parsed = [extract(o.get("content"), thinking) if "error" not in o else (None, False) for o in outs]
            return {**key, "answers": [a for a, _ in parsed], "format_ok": [f for _, f in parsed],
                    "finish": ["error" if "error" in o else o.get("finish") for o in outs]}
        res = []
        with open(out_path, "a") as sink:  # append as answers arrive, so an interrupted run keeps its work
            for i, fut in enumerate(asyncio.as_completed([one(*c) for c in todo])):
                row = await fut
                res.append(row)
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                if i % 200 == 0:
                    sink.flush()
                    print("done", i, "of", len(todo), round(time.time() - t0), "s", flush=True)
        stats = {"calls": len(todo), "completion_tokens": cl.completion_tokens, "errors": cl.errors,
                 "seconds": round(time.time() - t0)}
    jl_write(out_path, old + list(res))
    print(json.dumps(stats), flush=True)
    if stats["errors"] > max(5, 0.002 * stats["calls"]):  # Client.errors also counts failed forced-answer requests
        raise SystemExit(f"{stats['errors']} requests failed after retries ({stats['calls']} calls); see the vLLM logs")


async def phase_check(args):
    builder = json.loads(Path("/work/serve_state.json").read_text())["name"]
    docs = docs_by_id()
    items = jl_read(W / "items.jsonl")
    calls = []
    for r in items:
        base = {"who": builder, "iid": r["iid"]}
        calls.append(({**base, "mode": "selfcontained"}, SELF_CONTAINED.format(q=r["question"]), 1, False))
        if r["kind"].startswith("absent"):
            continue
        calls.append(({**base, "mode": "closed"}, CLOSED.format(q=r["question"]), 2, False))
        title, doc = oracle_for(r, docs)
        if doc:
            calls.append(({**base, "mode": "open"}, OPEN.format(q=r["question"], title=title, doc=doc), 1, False))
        if r["kind"].startswith("twohop_cross"):
            t1, d1 = oracle_for(r, docs, first_only=True)
            calls.append(({**base, "mode": "open_first_only"}, OPEN.format(q=r["question"], title=t1, doc=d1), 1, False))
        if r["kind"].startswith("twohop") and r.get("hop2_question"):
            calls.append(({**base, "mode": "hop2_closed"}, CLOSED.format(q=r["hop2_question"]), 1, False))

    def kw(key):
        k = {"temperature": 1.0, "max_tokens": 4096, "seed": args.seed}
        if key["mode"] == "selfcontained":
            k.update(temperature=0.0, max_tokens=2000)
        if "gpt-oss" in builder:
            k["reasoning_effort"] = "low"
        return k
    await run_calls(calls, W / "checks.jsonl", args, kw)


WORDING_JUDGE = "gpt-oss-120b"  # wording-only self-containment (v1 asked both builders and rejected fresh events they
# did not know: 63% / 46% of single-hop items)


def builder_pass(builders):
    """Items that pass every builder's checks (from verdicts.jsonl): self-contained by all builders; for questions with
    an oracle, open-book correct by all and closed-book wrong in every sample (prior-knowledge items skip the closed-book
    rule); cross-document two-hop must not be answered by all builders from the first document alone."""
    by = defaultdict(lambda: defaultdict(dict))
    for r in jl_read(W / "verdicts.jsonl"):
        if r["who"] in builders:
            by[r["iid"]][r["who"]][r["mode"]] = r["score"]
    keep = set()
    for r in jl_read(W / "items.jsonl"):
        v = by.get(r["iid"], {})
        sc2 = v.get(WORDING_JUDGE, {}).get("selfcontained2")
        if sc2 is not None:
            if not sc2[0]:
                continue
        elif any(b not in v or not v[b].get("selfcontained") or not v[b]["selfcontained"][0] for b in builders):
            continue
        if r["kind"].startswith("absent"):
            keep.add(r["iid"])
            continue
        need = builders
        if r["kind"].startswith("xling"):  # the English source passed both builders; translations need the checks run
            need = [b for b in builders if v.get(b, {}).get("open")] or builders
        if any(not v[b].get("open") or v[b]["open"][0] != 1 for b in need):
            continue
        if r["kind"] != "prior" and any(any(v[b].get("closed", [1])) for b in need):
            continue
        if r["kind"].startswith("twohop_cross") and all(v[b].get("open_first_only", [0])[0] == 1 for b in builders):
            continue
        keep.add(r["iid"])
    return keep


async def phase_check2(args):
    builder = json.loads(Path("/work/serve_state.json").read_text())["name"]
    calls = [({"who": builder, "iid": r["iid"], "mode": "selfcontained2"}, SELF_CONTAINED2.format(q=r["question"]), 1,
              False) for r in jl_read(W / "items.jsonl")]

    def kw(key):
        k = {"temperature": 0.0, "max_tokens": 2000, "seed": args.seed}
        if "gpt-oss" in builder:
            k["reasoning_effort"] = "low"
        return k
    await run_calls(calls, W / "checks.jsonl", args, kw)


async def phase_start(args):
    model = json.loads(Path("/work/serve_state.json").read_text())["name"]
    docs = docs_by_id()
    items = jl_read(W / "items.jsonl")
    if args.builders:
        ok = builder_pass(args.builders.split(","))
        print("items passing builder checks", len(ok), "of", len(items), flush=True)
        items = [r for r in items if r["iid"] in ok]
    calls = []
    for r in items:
        base = {"who": model, "iid": r["iid"]}
        if not r["kind"].startswith("absent"):
            calls.append(({**base, "mode": "closed"}, CLOSED.format(q=r["question"]), 4, True))
            title, doc = oracle_for(r, docs)
            if doc:
                calls.append(({**base, "mode": "open"}, OPEN.format(q=r["question"], title=title, doc=doc), 1, True))
            if r["kind"].startswith("twohop") and r.get("hop2_question"):
                calls.append(({**base, "mode": "hop2_closed"}, CLOSED.format(q=r["hop2_question"]), 2, True))
        if r["kind"].startswith("absent") or r["kind"] in ("single", "single_seed"):
            calls.append(({**base, "mode": "abstain"}, ABSTAIN_PROMPT.format(q=r["question"]), args.abstain_n, True))

    def kw(key):
        # thinking on, reasoning_effort low, bounded budget with forced answer (closed-book thinking at the default
        # xhigh effort ran into a 6,144-token cap on ~75% of pilot replies)
        return {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": args.seed, "_budget": args.max_tokens,
                "_effort": args.effort}
    await run_calls(calls, W / f"start_{model}.jsonl", args, kw)


def no_answer(a):
    """A sample with no answer: None (a failed request, an empty reply, thinking that never closed), "" (nothing after
    "Answer:") or the bare "Answer:" that an empty forced answer leaves. It is never sent to the judge and scores 0 in
    every mode, so only a judged ABSTAIN earns abstention credit. Before Nov 17 2026, None and "" scored 1 in abstain
    mode and the bare marker went to the judge."""
    return not (a or "").strip() or re.fullmatch(r"answer\s*:", a.strip(), re.IGNORECASE) is not None


async def phase_judge(args):
    from serve import Client
    items = {r["iid"]: r for r in jl_read(W / "items.jsonl")}
    rows = [r for p in sorted(W.glob("checks.jsonl")) + sorted(W.glob("start_*.jsonl")) for r in jl_read(p)]
    cache_path = W / "judge_cache.jsonl"
    cache = {(c["kind"], c["iid"], c["mode"], c["cand"]): c["verdict"] for c in jl_read(cache_path)} \
        if cache_path.exists() else {}

    def gold(r, mode):
        it = items[r["iid"]]
        if mode == "hop2_closed":
            return it["answer"], it.get("aliases", [])
        return it["answer"], it.get("aliases", [])
    todo = set()
    for r in rows:
        if r["iid"] not in items or r["mode"].startswith("selfcontained"):
            continue
        for a in r["answers"]:
            if no_answer(a):
                continue
            if r["mode"] == "abstain":
                todo.add(("abstain", r["iid"], "abstain", a))
            else:
                g, al = gold(r, r["mode"])
                if norm(a) not in {norm(g)} | {norm(x) for x in al}:
                    todo.add(("correct", r["iid"], r["mode"] if r["mode"] == "hop2_closed" else "main", a))
    todo = [t for t in todo if t not in cache]
    print("judge calls", len(todo), flush=True)
    async with Client(concurrency=args.concurrency) as cl:
        async def one(t):
            kind, iid, mode, cand = t
            it = items[iid]
            if kind == "abstain":
                content = ABSTAIN_JUDGE.format(q=it["question"], c=cand)
            else:
                q = it["hop2_question"] if mode == "hop2_closed" else it["question"]
                al = f" (also acceptable: {'; '.join(it.get('aliases', []))})" if it.get("aliases") else ""
                content = JUDGE.format(q=q, a=it["answer"], aliases=al, c=cand)
            outs = await cl.chat([{"role": "user", "content": content}], temperature=0.0, max_tokens=2000,
                                 reasoning_effort="low", seed=0)
            text = (outs[0].get("content") or "").strip().upper()
            return {"kind": kind, "iid": iid, "mode": mode, "cand": cand, "verdict": text.split()[0] if text else "NONE"}
        if todo:  # fail closed: a judge that cannot answer (e.g. a missing offline tokenizer file) is an infra error
            probe = await one(todo[0])
            if probe["verdict"] == "NONE":
                raise SystemExit("judge probe returned no verdict; see the judge server log")
        res = await asyncio.gather(*(one(t) for t in todo))
    failed = sum(c["verdict"] == "NONE" for c in res)
    with open(cache_path, "a") as f:
        for c in res:
            if c["verdict"] == "NONE":  # never cache a failed call, so a rerun retries it
                continue
            cache[(c["kind"], c["iid"], c["mode"], c["cand"])] = c["verdict"]
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print("judge failures", failed, flush=True)
    if failed > max(5, 0.002 * len(res)):
        raise SystemExit(f"{failed} of {len(res)} judge calls returned no verdict")
    out = []
    for r in rows:
        if r["iid"] not in items:
            continue
        if r["mode"].startswith("selfcontained"):
            out.append({**r, "score": [1 if (a or "").upper().startswith("YES") or "YES" in (a or "").upper()[:5] else 0
                                       for a in r["answers"]]})
            continue
        sc = []
        for a in r["answers"]:
            if no_answer(a):
                sc.append(0)
            elif r["mode"] == "abstain":
                sc.append(1 if cache.get(("abstain", r["iid"], "abstain", a), "").startswith("ABSTAIN") else 0)
            else:
                g, al = gold(r, r["mode"])
                m = r["mode"] if r["mode"] == "hop2_closed" else "main"
                sc.append(1 if norm(a) in {norm(g)} | {norm(x) for x in al}
                          or cache.get(("correct", r["iid"], m, a), "").startswith("CORRECT") else 0)
        out.append({**r, "score": sc})
    jl_write(W / "verdicts.jsonl", out)
    print("verdict rows", len(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["gen", "filter", "check", "check2", "start", "judge"])
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--concurrency", type=int, default=384)
    ap.add_argument("--max-tokens", type=int, default=4096, help="start: thinking budget before a forced answer")
    ap.add_argument("--effort", default="low", help="start: Qwen3.8 reasoning_effort")
    ap.add_argument("--real-absent", type=int, default=250)
    ap.add_argument("--absent-batches", type=int, default=40)
    ap.add_argument("--builders", default="", help="start: only items passing these builders' checks")
    ap.add_argument("--abstain-n", type=int, default=2, help="start: samples per abstention prompt")
    a = ap.parse_args()
    W.mkdir(parents=True, exist_ok=True)
    if a.phase == "gen":
        asyncio.run(phase_gen(a))
    elif a.phase == "filter":
        phase_filter(a)
    elif a.phase == "check":
        asyncio.run(phase_check(a))
    elif a.phase == "check2":
        asyncio.run(phase_check2(a))
    elif a.phase == "start":
        asyncio.run(phase_start(a))
    else:
        asyncio.run(phase_judge(a))


if __name__ == "__main__":
    main()
