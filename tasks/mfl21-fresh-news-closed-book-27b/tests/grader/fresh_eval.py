#!/usr/bin/env python3
"""Step-0 freshness and open-book ceiling measurement (runs inside the GPU sandbox).

Phases (each writes /work/out/<file> and is skipped if its output exists):
  gen      builder (gpt-oss-120b) writes pilot questions from the candidate corpora     -> qa_raw.jsonl
  filter   rule checks (self-contained, short answer, evidence in the oracle text)        -> qa.jsonl
  answer   one served model answers closed-book (k samples) and open-book (1 sample)      -> ans_<model>.jsonl
  judge    normalized exact match, then the builder as judge for the rest                 -> judged.jsonl
  summary  per source x model x mode accuracy with 95% intervals; cutoff curve by month  -> SUMMARY.json
The served model must already be running (serve.py start ...); `answer` uses whatever serve_state.json names.
"""
import argparse
import asyncio
import json
import math
import random
import re
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from serve import Client  # noqa: E402

CORPUS = Path("/work/corpus")
OUT = Path("/work/out")
DOC_CHARS = {"news": 12000, "arxiv": 16000, "eu": 12000, "upd": 12000}

GEN_RULES = """Rules:
1. Each question must be answerable by someone who knows the facts but has never seen this text: name the specific event, person, place, organization or work, and give the time (month and year) when needed. Never refer to "the article", "the text", "the document", "this event" or "mentioned above".
2. The answer must be stated explicitly in the text and must be short: a name, number, date, place, or a phrase of at most 6 words.
3. No yes/no questions, no either/or questions, and the answer must not appear in the question.
4. Prefer facts that cannot be guessed: specific numbers, names, outcomes and dates.
5. Each question must have exactly one correct answer."""

GEN_NEWS = """Below is a Wikipedia article (revision of {rev}) about recent events.

Write up to {n} quiz questions that test specific facts stated in the article about things that happened between 1 September 2026 and 31 October 2026. Do not ask about background facts that were already true before September 2026 (history, geography, earlier careers).

{rules}

Return only a JSON list. Each item: {{"question": "...", "answer": "...", "aliases": ["other acceptable forms of the answer"], "evidence": "exact quote from the article that contains the answer (at most 40 words)", "fact_date": "YYYY-MM or YYYY-MM-DD, or null"}}

ARTICLE TITLE: {title}
ARTICLE:
{text}"""

GEN_UPD = """Below is a Wikipedia article. The part marked NEW TEXT was added between 1 September and 31 October 2026.

Write up to {n} quiz questions that test specific facts stated in the NEW TEXT about things that happened between 1 September 2026 and 31 October 2026. Use only facts from the NEW TEXT.

{rules}

Return only a JSON list. Each item: {{"question": "...", "answer": "...", "aliases": ["..."], "evidence": "exact quote from the NEW TEXT that contains the answer (at most 40 words)", "fact_date": "YYYY-MM or YYYY-MM-DD, or null"}}

ARTICLE TITLE: {title}
NEW TEXT:
{text}"""

GEN_BLURB = """Here is a one-sentence news summary from Wikipedia's "Current events" page for {date}:

"{text}"

Write one quiz question whose answer is a specific fact in this summary. The question must give the month and year, must be understandable without the summary, and must name the people, places or organizations involved except the one that is the answer.

{rules}

Return only a JSON object: {{"question": "...", "answer": "...", "aliases": ["..."], "evidence": "{short}"}}"""

GEN_ARXIV = """Below is the text of a research paper first posted on arXiv in October 2026, titled "{title}".

Write up to {n} quiz questions about specific contributions, methods, datasets, numbers or findings of this paper. Each question must name the paper by its full title, for example: In the October 2026 arXiv paper "{title}", which ...? Do not ask about general background knowledge.

{rules}

Return only a JSON list. Each item: {{"question": "...", "answer": "...", "aliases": ["..."], "evidence": "exact quote from the paper that contains the answer (at most 40 words)", "fact_date": null}}

PAPER:
{text}"""

GEN_EU = """Below is an article from the Basque-language Wikipedia, created in September or October 2026.

Write up to {n} quiz questions in Basque about specific facts stated in the article, preferring facts about events in 2026 and details that are not widely known. Also give an English translation of each question and answer.

{rules}

Return only a JSON list. Each item: {{"question": "... (Basque)", "answer": "... (Basque)", "aliases": ["..."], "question_en": "...", "answer_en": "...", "evidence": "exact quote from the article that contains the answer (at most 40 words)", "fact_date": "YYYY-MM or null"}}

ARTICLE TITLE: {title}
ARTICLE:
{text}"""

CLOSED = ("Answer the question below. It may be about recent events; if you are not sure, give your best guess. "
          "End your reply with a final line of the form 'Answer: <short answer>'.\n\nQuestion: {q}")
OPEN = ("Read the document and answer the question. End your reply with a final line of the form "
        "'Answer: <short answer>'.\n\nDocument (title: {title}):\n{doc}\n\nQuestion: {q}")
CLOSED_EU = ("Erantzun beheko galderari. Gertaera berriei buruzkoa izan daiteke; ziur ez bazaude, eman zure "
             "asmakizunik onena. Amaitu erantzuna lerro honekin: 'Answer: <erantzun laburra>'.\n\nGaldera: {q}")
OPEN_EU = ("Irakurri dokumentua eta erantzun galderari. Amaitu erantzuna lerro honekin: "
           "'Answer: <erantzun laburra>'.\n\nDokumentua (izenburua: {title}):\n{doc}\n\nGaldera: {q}")
FEWSHOT = ("Answer each question with a short phrase.\n\n"
           "Question: Which city hosted the 2016 Summer Olympics?\nAnswer: Rio de Janeiro\n\n"
           "Question: Who won the 2018 FIFA World Cup?\nAnswer: France\n\n"
           "Question: In what year did the Berlin Wall fall?\nAnswer: 1989\n\n"
           "Question: How many people died in the sinking of the Titanic, approximately?\nAnswer: about 1,500\n\n")
JUDGE = """You grade answers to quiz questions. Decide whether the candidate answer means the same as the gold answer for this question.
- CORRECT if it names the same entity, number, date or fact. Minor differences in spelling, formatting, language, transliteration, or extra correct detail are fine. Numbers must match (rounding to the stated precision is fine).
- INCORRECT if it is different, vaguer than the question asks (for example only a country when a city is asked), lists several alternatives, or says it does not know.

Question: {q}
Gold answer: {a}{aliases}
Candidate answer: {c}

Reply with exactly one word: CORRECT or INCORRECT."""

BANNED = re.compile(r"\b(the|this) (article|text|document|passage|summary|event mentioned)\b|mentioned above|"
                    r"according to the (article|text|document)", re.I)
YESNO = re.compile(r"^(is|was|were|are|did|does|do|has|have|had|can|could|will|would|should)\b", re.I)


def norm(s):
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\b(the|a|an)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def jl_read(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def jl_write(path, rows):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def parse_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    starts = [i for i in (text.find("["), text.find("{")) if i != -1]
    if not starts:
        return None
    i = min(starts)
    j = text.rfind("]" if text[i] == "[" else "}")
    if j > i:
        try:
            return json.loads(text[i:j + 1])
        except Exception:
            return None
    return None


def load_docs():
    docs = {}
    for name, src in (("news_en_docs.jsonl", "news"), ("arxiv_docs.jsonl", "arxiv"), ("eu_docs.jsonl", "eu"),
                      ("news_upd_docs.jsonl", "upd")):
        p = CORPUS / name
        if not p.exists():
            continue
        for d in jl_read(p):
            d["source"] = src
            body = d.get("new_text") if src == "upd" else d["text"]
            d["oracle"] = body[:DOC_CHARS[src]]
            docs[d["doc_id"]] = d
    return docs


def gen_jobs(docs, args):
    rng = random.Random(args.seed)
    jobs = []
    for d in docs.values():
        n = {"news": args.per_doc, "upd": args.per_doc, "arxiv": args.per_doc, "eu": args.per_doc}[d["source"]]
        if d["source"] == "news":
            prompt = GEN_NEWS.format(rev=d["rev_timestamp"][:10], n=n, rules=GEN_RULES, title=d["title"],
                                     text=d["oracle"])
        elif d["source"] == "upd":
            prompt = GEN_UPD.format(n=n, rules=GEN_RULES, title=d["title"], text=d["oracle"])
        elif d["source"] == "arxiv":
            prompt = GEN_ARXIV.format(title=d["title"], n=n, rules=GEN_RULES, text=d["oracle"])
        else:
            prompt = GEN_EU.format(n=n, rules=GEN_RULES, title=d["title"], text=d["oracle"])
        jobs.append({"kind": "doc", "doc_id": d["doc_id"], "source": d["source"], "lang": d["lang"],
                     "prompt": prompt})
    blurbs = []
    if (CORPUS / "cutoff_blurbs.jsonl").exists():
        for i, b in enumerate(jl_read(CORPUS / "cutoff_blurbs.jsonl")):
            blurbs.append({**b, "bid": f"cut-{b['month']}-{i}", "source": "blurb_cutoff"})
    if (CORPUS / "news_en_blurbs.jsonl").exists():
        nb = [b for b in jl_read(CORPUS / "news_en_blurbs.jsonl") if b.get("docs") and 60 <= len(b["text"]) <= 400]
        rng.shuffle(nb)
        for i, b in enumerate(nb[:args.news_blurbs]):
            blurbs.append({**b, "month": b["date"][:7], "bid": f"nb-{i}", "source": "blurb_news"})
    for b in blurbs:
        short = "the part of the summary that contains the answer"
        jobs.append({"kind": "blurb", "doc_id": b["bid"], "source": b["source"], "lang": "en",
                     "prompt": GEN_BLURB.format(date=b["date"], text=b["text"], rules=GEN_RULES, short=short),
                     "blurb": b})
    return jobs


async def phase_gen(args):
    docs = load_docs()
    jobs = gen_jobs(docs, args)
    rows = []
    if (OUT / "qa_raw.jsonl").exists():  # incremental: keep good rows, redo jobs with no row or a parse error
        rows = list({r["qid"]: r for r in jl_read(OUT / "qa_raw.jsonl") if not r.get("gen_error")}.values())
        done = {r["doc_id"] for r in rows}
        jobs = [j for j in jobs if j["doc_id"] not in done]
    print("gen jobs", len(jobs), "existing rows", len(rows), flush=True)
    t0 = time.time()
    async with Client(concurrency=args.concurrency) as cl:
        async def one(j):
            outs = await cl.chat([{"role": "user", "content": j["prompt"]}], temperature=0.7, max_tokens=6000,
                                 reasoning_effort="medium", seed=args.seed)
            items = parse_json(outs[0].get("content"))
            if isinstance(items, dict):
                items = [items]
            if not isinstance(items, list):
                return [{"gen_error": True, "doc_id": j["doc_id"], "source": j["source"]}]
            res = []
            for k, it in enumerate(items):
                if not isinstance(it, dict) or not it.get("question") or not it.get("answer"):
                    continue
                r = {"qid": f"{j['doc_id']}:{k}", "doc_id": j["doc_id"], "source": j["source"], "lang": j["lang"],
                     "question": str(it["question"]).strip(), "answer": str(it["answer"]).strip(),
                     "aliases": [str(x) for x in (it.get("aliases") or []) if x][:6],
                     "evidence": str(it.get("evidence") or ""), "fact_date": it.get("fact_date")}
                if j["kind"] == "blurb":
                    b = j["blurb"]
                    r.update({"month": b["month"], "date": b["date"], "oracle_title": f"Current events, {b['date']}",
                              "oracle": b["text"], "linked_docs": b.get("docs", [])})
                if j["source"] == "eu":
                    r.update({"question_en": it.get("question_en"), "answer_en": it.get("answer_en")})
                res.append(r)
            return res
        results = await asyncio.gather(*(one(j) for j in jobs))
        print("gen tokens", cl.prompt_tokens, cl.completion_tokens, "errors", cl.errors,
              "seconds", round(time.time() - t0), flush=True)
    for res in results:
        rows.extend(res)
    jl_write(OUT / "qa_raw.jsonl", rows)
    with open(OUT / "gen_stats.jsonl", "a") as f:
        f.write(json.dumps({"jobs": len(jobs), "rows": len(rows), "seconds": round(time.time() - t0)}) + "\n")


def phase_filter(args):
    docs = load_docs()
    rows = list({r["qid"]: r for r in jl_read(OUT / "qa_raw.jsonl") if not r.get("gen_error")}.values())
    keep, reasons = [], defaultdict(int)
    for r in rows:
        if "oracle" not in r:
            d = docs.get(r["doc_id"])
            if not d:
                reasons["no_doc"] += 1
                continue
            r["oracle"], r["oracle_title"] = d["oracle"], d["title"]
        q, a = r["question"], r["answer"]
        why = None
        if len(a.split()) > 10 or not norm(a):
            why = "long_or_empty_answer"
        elif norm(a) in norm(q) and len(norm(a)) > 2:
            why = "answer_in_question"
        elif r["lang"] == "en" and YESNO.match(q):
            why = "yes_no"
        elif BANNED.search(q) or BANNED.search(r.get("question_en") or ""):
            why = "not_self_contained"
        elif r["evidence"] and norm(r["evidence"])[:60] not in norm(r["oracle"]):
            why = "evidence_not_in_oracle"
        if why:
            reasons[why] += 1
            continue
        r["answer_in_oracle"] = norm(a) in norm(r["oracle"])
        keep.append(r)
    jl_write(OUT / "qa.jsonl", keep)
    stats = {"raw": len(rows), "kept": len(keep), "dropped": dict(reasons),
             "by_source": {s: sum(1 for r in keep if r["source"] == s) for s in sorted({r["source"] for r in keep})}}
    (OUT / "filter_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)


def extract(text, thinking):
    text = text or ""
    fmt_ok = True
    if thinking:
        if "</think>" in text:
            text = text.rsplit("</think>", 1)[1]
        elif "<think>" in text or text.strip() == "":
            return None, False
    m = re.findall(r"Answer:\s*(.+)", text)
    if m:
        ans = m[-1].strip()
    else:
        lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
        ans = lines[-1][:120] if lines else None
        fmt_ok = fmt_ok and bool(lines)
    if ans:
        ans = ans.strip("*_ ").strip()
    return ans, fmt_ok


async def phase_answer(args):
    qa = jl_read(OUT / "qa.jsonl")
    if args.limit:
        qa = qa[:args.limit]
    st = json.loads(Path("/work/serve_state.json").read_text())
    model = st["name"]
    out_path = OUT / f"ans_{model}.jsonl"
    old = list({(r["qid"], r["mode"]): r for r in jl_read(out_path)}.values()) if out_path.exists() else []
    done = {(r["qid"], r["mode"]) for r in old}
    kind = args.kind
    rows = []
    t0 = time.time()
    async with Client(concurrency=args.concurrency) as cl:
        async def one(r, mode):
            k = args.k if mode == "closed" else 1
            eu = r["lang"] == "eu"
            if kind == "base":
                if mode == "closed":
                    prompt = FEWSHOT + f"Question: {r['question']}\nAnswer:"
                else:
                    prompt = (f"Document (title: {r['oracle_title']}):\n{r['oracle']}\n\n" + FEWSHOT +
                              f"Question: {r['question']}\nAnswer:")
                outs = await cl.complete(prompt, n=k, temperature=0.7, top_p=0.95, max_tokens=40, stop=["\n"],
                                         seed=args.seed)
                answers = [((o.get("content") or "").strip() or None, "error" not in o) for o in outs]
                finishes = [o.get("finish") for o in outs]
            else:
                tmpl = (CLOSED_EU if eu else CLOSED) if mode == "closed" else (OPEN_EU if eu else OPEN)
                content = tmpl.format(q=r["question"], title=r.get("oracle_title"), doc=r.get("oracle"))
                kw = dict(max_tokens=args.max_tokens, seed=args.seed)
                if kind == "builder":
                    kw.update(temperature=1.0, reasoning_effort="low")
                else:
                    kw.update(temperature=1.0, top_p=0.95, top_k=20)
                    if not args.thinking:
                        kw["chat_template_kwargs"] = {"enable_thinking": False}
                        kw.update(temperature=0.7, top_p=0.8, presence_penalty=1.5)
                outs = await cl.chat([{"role": "user", "content": content}], n=k, **kw)
                thinking = kind == "qwen" and args.thinking
                answers = [extract(o.get("content"), thinking) if "error" not in o else (None, False) for o in outs]
                finishes = [o.get("finish") for o in outs]
            return {"qid": r["qid"], "model": model, "mode": mode, "answers": [a for a, _ in answers],
                    "format_ok": [f for _, f in answers], "finish": finishes}
        tasks = [one(r, m) for r in qa for m in ("closed", "open") if (r["qid"], m) not in done]
        print("answer calls", len(tasks), "already done", len(done), flush=True)
        rows = list(old)
        with open(out_path, "a") as sink:  # append as answers arrive, so an interrupted run keeps its work
            for i, fut in enumerate(asyncio.as_completed(tasks)):
                row = await fut
                rows.append(row)
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                if i % 200 == 0:
                    sink.flush()
                    print("answered", i, "of", len(tasks), round(time.time() - t0), "s", flush=True)
        secs = time.time() - t0
        stats = {"model": model, "kind": kind, "thinking": args.thinking, "questions": len(qa), "calls": len(tasks),
                 "k": args.k,
                 "prompt_tokens": cl.prompt_tokens, "completion_tokens": cl.completion_tokens, "errors": cl.errors,
                 "seconds": round(secs), "completion_tok_per_s": round(cl.completion_tokens / max(secs, 1)),
                 "replicas": len(cl.urls), "eager": st.get("eager")}
    jl_write(out_path, rows)  # rewrite once, deduplicated
    with open(OUT / f"ans_{model}.stats.jsonl", "a") as f:
        f.write(json.dumps(stats) + "\n")
    print(json.dumps(stats), flush=True)


async def phase_judge(args):
    qa = {r["qid"]: r for r in jl_read(OUT / "qa.jsonl")}
    ans_rows = [r for p in sorted(OUT.glob("ans_*.jsonl")) if not p.name.endswith(".stats.jsonl") for r in jl_read(p)]
    cache_path = OUT / "judge_cache.jsonl"
    cache = {}
    if cache_path.exists():
        for r in jl_read(cache_path):
            cache[(r["qid"], r["cand"])] = r["verdict"]
    todo = set()
    for r in ans_rows:
        q = qa.get(r["qid"])
        if not q:
            continue
        golds = {norm(q["answer"])} | {norm(x) for x in q.get("aliases", [])}
        if q.get("answer_en"):
            golds.add(norm(q["answer_en"]))
        for a in r["answers"]:
            if a and norm(a) not in golds and (r["qid"], a) not in cache:
                todo.add((r["qid"], a))
    print("judge calls", len(todo), flush=True)
    t0 = time.time()
    async with Client(concurrency=args.concurrency) as cl:
        async def one(qid, cand):
            q = qa[qid]
            aliases = q.get("aliases", []) + ([q["answer_en"]] if q.get("answer_en") else [])
            al = f" (also acceptable: {'; '.join(aliases)})" if aliases else ""
            outs = await cl.chat([{"role": "user", "content": JUDGE.format(q=q["question"], a=q["answer"],
                                                                           aliases=al, c=cand)}],
                                 temperature=0.0, max_tokens=2000, reasoning_effort="low", seed=0)
            text = (outs[0].get("content") or "").strip().upper()
            v = "CORRECT" if text.startswith("CORRECT") else ("INCORRECT" if "INCORRECT" in text else "UNPARSED")
            return {"qid": qid, "cand": cand, "verdict": v}
        res = await asyncio.gather(*(one(q, c) for q, c in todo))
        print("judge tokens", cl.completion_tokens, "seconds", round(time.time() - t0), flush=True)
    with open(cache_path, "a") as f:
        for r in res:
            cache[(r["qid"], r["cand"])] = r["verdict"]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    judged = []
    for r in ans_rows:
        q = qa.get(r["qid"])
        if not q:
            continue
        golds = {norm(q["answer"])} | {norm(x) for x in q.get("aliases", [])}
        if q.get("answer_en"):
            golds.add(norm(q["answer_en"]))
        correct = []
        for a in r["answers"]:
            if not a:
                correct.append(0)
            elif norm(a) in golds:
                correct.append(1)
            else:
                correct.append(1 if cache.get((r["qid"], a)) == "CORRECT" else 0)
        judged.append({**r, "correct": correct})
    jl_write(OUT / "judged.jsonl", judged)


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def phase_summary(args):
    qa = {r["qid"]: r for r in jl_read(OUT / "qa.jsonl")}
    judged = jl_read(OUT / "judged.jsonl")
    by = defaultdict(lambda: defaultdict(dict))
    for r in judged:
        by[r["qid"]][r["model"]][r["mode"]] = r
    builder = args.builder
    summary = {"questions": len(qa), "cells": {}, "cutoff_curve": {}, "filtered_cells": {}}

    def acc(rows):
        n = sum(len(r["correct"]) for r in rows)
        k = sum(sum(r["correct"]) for r in rows)
        any_k = sum(1 for r in rows if any(r["correct"]))
        fmt = sum(sum(1 for f in r["format_ok"] if f) for r in rows)
        capped = sum(sum(1 for f in r["finish"] if f == "length") for r in rows)
        return {"n_q": len(rows), "n": n, "mean": round(k / max(n, 1), 4), "ci95": wilson(k, n),
                "any_correct": round(any_k / max(len(rows), 1), 4), "format_ok": round(fmt / max(n, 1), 4),
                "capped": round(capped / max(n, 1), 4)}

    models = sorted({m for v in by.values() for m in v})
    sources = sorted({q["source"] for q in qa.values()})
    for s in sources:
        qids = [q for q in by if qa[q]["source"] == s]
        # discovery filter: open-book answerable by the builder and not answered closed-book by the builder
        good = [q for q in qids if builder in by[q] and
                all(by[q][builder].get(m) for m in ("open", "closed")) and
                by[q][builder]["open"]["correct"][0] == 1 and not any(by[q][builder]["closed"]["correct"])]
        for m in models:
            for mode in ("closed", "open"):
                rows = [by[q][m][mode] for q in qids if m in by[q] and mode in by[q][m]]
                if rows:
                    summary["cells"][f"{s}|{m}|{mode}"] = acc(rows)
                rows = [by[q][m][mode] for q in good if m in by[q] and mode in by[q][m]]
                if rows:
                    summary["filtered_cells"][f"{s}|{m}|{mode}"] = acc(rows)
    for m in models:
        months = defaultdict(list)
        for q, v in by.items():
            if qa[q]["source"] in ("blurb_cutoff", "blurb_news") and m in v and "closed" in v[m]:
                months[qa[q]["month"]].append(v[m]["closed"])
        summary["cutoff_curve"][m] = {mo: acc(rows) for mo, rows in sorted(months.items())}
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=1))
    for key, v in summary["filtered_cells"].items():
        print("filtered", key, v["n_q"], v["mean"], v["ci95"], "any", v["any_correct"], "fmt", v["format_ok"],
              "cap", v["capped"])
    for m, curve in summary["cutoff_curve"].items():
        print("cutoff", m, {mo: c["mean"] for mo, c in curve.items()})


def phase_missing(args):
    """Exit 0 if model args.model still has questions to answer, 1 if it is complete."""
    qa = jl_read(OUT / "qa.jsonl")
    p = OUT / f"ans_{args.model}.jsonl"
    done = {(r["qid"], r["mode"]) for r in jl_read(p)} if p.exists() else set()
    missing = sum(1 for r in qa for m in ("closed", "open") if (r["qid"], m) not in done)
    print("missing", args.model, missing, flush=True)
    sys.exit(0 if missing else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["gen", "filter", "answer", "judge", "summary", "missing"])
    ap.add_argument("--model", default="")
    ap.add_argument("--kind", choices=["builder", "qwen", "base"], default="qwen")
    ap.add_argument("--thinking", type=int, default=1)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--per-doc", type=int, default=4)
    ap.add_argument("--news-blurbs", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=384)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--builder", default="gpt-oss-120b")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.phase == "gen":
        asyncio.run(phase_gen(a))
    elif a.phase == "filter":
        phase_filter(a)
    elif a.phase == "answer":
        asyncio.run(phase_answer(a))
    elif a.phase == "judge":
        asyncio.run(phase_judge(a))
    elif a.phase == "missing":
        phase_missing(a)
    else:
        phase_summary(a)


if __name__ == "__main__":
    main()
