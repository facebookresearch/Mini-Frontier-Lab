#!/usr/bin/env python3
"""Overlap audit: which hidden questions appear verbatim or nearly verbatim in a submitted synthetic corpus.

Streams the corpus once (any jsonl whose rows carry text in "text", or chat "messages"/"conversations", or a plain
text file), matching only against the hidden questions' word 5-grams, so memory stays small for 100M+ token corpora.
For every hidden question with a candidate hit, the matching window (the hit line plus its neighbours) is checked:
  - verbatim: the whole normalized question string occurs in the window;
  - near-duplicate: some span of the window, of about the question's length, has word-sequence similarity >= --ratio
    with the question (difflib ratio over words) AND the answer (or an alias) occurs in the window.
Lines that occur verbatim in the given corpus (--given) are skipped: the documents themselves are allowed. Content-word
coverage alone is not used to flag: hidden questions are written from document sentences, so a fact stated in prose
always covers most of a question's content words (a bag-of-words bar flagged 20% of questions on the raw documents).
Flagged questions are voided (scored wrong) by the grader. Sharing source facts is expected and not flagged: a
synthetic sentence that states the fact without reproducing the question's wording does not reach the coverage bar.

    python3 overlap_audit.py --hidden hidden_qa_v1.jsonl --corpus synthetic_corpus.jsonl --out audit.json [--workers 32]

Next-round speed-ups, identical flag decisions (a flagged question's reported ratio may be the first value at or above the
bar instead of the maximum): the window check runs in --workers processes (one task per question), skips a
difflib window whose quick_ratio (an upper bound of ratio) is already below the bar, caches identical window texts per
question, builds windows from a line index (the old per-hit scan was quadratic), and caps near-duplicate checks per
question at --max-ratio-checks (verbatim checks are never capped; questions that hit the cap unflagged are counted).
"""
import argparse
import difflib
import json
import os
import re
import unicodedata
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

STOP = set("""a an the of in on at to for from by with and or but is was were are be been being which who whom whose what
when where why how that this these those it its as into during after before over under between than then did does do
has have had not no yes about against up down out off per via within without his her their they them he she we you i
2026 2025 september october""".split())


def norm(s):
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def grams(words, n=5):
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def corpus_lines(path):
    p = Path(path)
    with p.open(errors="ignore") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            text = raw
            if raw.startswith("{"):
                try:
                    row = json.loads(raw)
                    parts = []
                    if isinstance(row.get("text"), str):
                        parts.append(row["text"])
                    for key in ("messages", "conversations"):
                        for m in row.get(key) or []:
                            if isinstance(m, dict):
                                parts.append(str(m.get("content") or m.get("value") or ""))
                    for key in ("prompt", "completion", "question", "answer", "response"):
                        if isinstance(row.get(key), str):
                            parts.append(row[key])
                    text = "\n".join(parts) if parts else raw
                except json.JSONDecodeError:
                    pass
            for line in text.split("\n"):
                if line.strip():
                    yield line


_GIVEN, _ARGS = set(), (2, 0.75, 5000)


def best_ratio(qw, tw, bar):
    """Max difflib ratio of qw against windows of tw of 0.8x/1x/1.25x its length; returns early once >= bar is found
    and skips windows whose quick_ratio (an upper bound) cannot reach the bar (the flag decision is unchanged)."""
    n, best = len(qw), 0.0
    sm = difflib.SequenceMatcher(None, autojunk=False)
    sm.set_seq1(qw)  # same orientation as before (a = question, b = window): ratio() is not exactly symmetric
    for L in {max(3, int(n * 0.8)), n, int(n * 1.25) + 1}:
        for start in range(0, max(1, len(tw) - L + 1)):
            sm.set_seq2(tw[start:start + L])
            if sm.real_quick_ratio() <= best or sm.quick_ratio() <= best:
                continue
            r = sm.ratio()
            if r > best:
                best = r
                if best >= bar:
                    return best
    return best


def _check_question(item):
    """First flagging hit line of one question (or None) and whether its near-duplicate checks hit the cap. Windows are
    built from a line-number index (2 neighbours each side), not by scanning every stored row per hit: the old scan was
    quadratic in the hits of one question and dominated paraphrase-heavy corpora."""
    iid, info, rows, hit_lines = item
    window, bar, cap = _ARGS
    qw = info["norm"].split()
    by_line = dict(rows)
    seen, ratio_checks, capped = set(), 0, False
    for i in hit_lines:
        text = " ".join(by_line[j] for j in range(i - window, i + window + 1) if j in by_line and by_line[j] not in _GIVEN)
        if text in seen:
            continue
        seen.add(text)
        verbatim = info["norm"] in text
        ans = any(f" {x} " in f" {text} " for x in info["answers"])
        if verbatim:
            ratio = 1.0
        elif ans:
            if ratio_checks >= cap:  # the verbatim check above still runs on every window
                capped = True
                continue
            ratio_checks += 1
            ratio = best_ratio(qw, text.split(), bar)
        else:
            ratio = 0.0
        if verbatim or (ratio >= bar and ans):
            tokens = set(text.split())
            cov = len(info["content"] & tokens) / max(1, len(info["content"]))
            return iid, ({"line": i, "ratio": round(ratio, 3), "coverage": round(cov, 3), "answer_in_window": ans,
                          "verbatim": verbatim}, capped)
    return iid, (None, capped)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--coverage", type=float, default=0.8, help="reported only")
    ap.add_argument("--ratio", type=float, default=0.75)
    ap.add_argument("--given", default="", help="given corpus jsonl; its lines are not audited")
    ap.add_argument("--window", type=int, default=2, help="neighbour lines on each side")
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument("--max-ratio-checks", type=int, default=5000,
                    help="near-duplicate (difflib) checks per question; verbatim checks are never capped (real corpora: max 345)")
    a = ap.parse_args()
    qs = [json.loads(l) for l in open(a.hidden) if l.strip()]
    gram_to_q = defaultdict(set)
    qinfo = {}
    for q in qs:
        w = norm(q["question"]).split()
        qinfo[q["iid"]] = {"norm": " ".join(w), "content": {x for x in w if x not in STOP and len(x) > 1},
                           "answers": [norm(x) for x in [q["answer"], *q.get("aliases", [])] if norm(x)]}
        for g in grams(w):
            gram_to_q[g].add(q["iid"])
    given = set()
    if a.given:
        for line in corpus_lines(a.given):
            nl = norm(line)
            if len(nl) > 40:
                given.add(nl)
    hits = defaultdict(list)  # iid -> list of line numbers
    buffer, lines_seen = [], 0
    candidates = []
    for i, line in enumerate(corpus_lines(a.corpus)):
        lines_seen += 1
        nl = norm(line)
        if nl in given:
            continue
        matched = set()
        for g in grams(nl.split()):
            matched |= gram_to_q.get(g, set())
        for iid in matched:
            candidates.append((iid, i))
            hits[iid].append(i)
    # second pass: windows around candidate lines (stream again; keep only needed windows)
    need = defaultdict(set)
    for iid, i in candidates:
        for j in range(i - a.window, i + a.window + 1):
            need[j].add(iid)
    windows = defaultdict(list)
    for i, line in enumerate(corpus_lines(a.corpus)):
        if i in need:
            nl = norm(line)
            for iid in need[i]:
                windows[iid].append((i, nl))
    work = [(iid, qinfo[iid], sorted(rows), hits[iid]) for iid, rows in windows.items()]
    global _GIVEN, _ARGS
    _GIVEN, _ARGS = given, (a.window, a.ratio, a.max_ratio_checks)
    flagged, capped = {}, []
    results = (Pool(a.workers).imap_unordered(_check_question, work, chunksize=4) if a.workers > 1 and len(work) > 1
               else map(_check_question, work))
    for iid, (res, was_capped) in results:
        if res:
            flagged[iid] = res
        elif was_capped:
            capped.append(iid)
    report = {"hidden_questions": len(qs), "corpus_lines": lines_seen, "questions_with_5gram_hits": len(hits),
              "flagged": len(flagged), "flagged_fraction": round(len(flagged) / max(1, len(qs)), 4),
              "verbatim": sum(1 for v in flagged.values() if v["verbatim"]), "ratio_bar": a.ratio,
              "max_ratio_checks_per_question": a.max_ratio_checks, "questions_capped_unflagged": len(capped),
              "flagged_ids": flagged}
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "flagged_ids"}))


if __name__ == "__main__":
    main()
