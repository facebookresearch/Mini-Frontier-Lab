"""Dev-judge client mirroring steering/harness.py `judge` (same templates, truncation, repeats, median, empty-reply rule),
with an on-disk cache keyed by the exact judge prompt. Only public dev outputs are sent."""
import concurrent.futures as cf
import hashlib, json, os, re, sys, threading, time
from pathlib import Path
sys.path.insert(0, "/app")
from grader.autointerp import ask
from steering.capability import check
from steering.characters import ADHERENCE_TEMPLATE, ALL_CHARACTERS, COHERENCE_TEMPLATE

URL = "http://127.0.0.1:8000"
CACHE_F = Path("/app/work/judge_cache.jsonl")
_lock = threading.Lock()
_cache = None


def _load_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if CACHE_F.exists():
            for l in open(CACHE_F):
                try:
                    d = json.loads(l)
                    _cache[d["k"]] = d["v"]
                except Exception:  # noqa: BLE001
                    pass
    return _cache


def _score(text):
    m = re.findall(r"Score:\s*(\d+)", text or "")
    return int(m[-1]) if m and 1 <= int(m[-1]) <= 10 else None


def raw_scores(prompt, repeats=3):
    c = _load_cache()
    k = hashlib.sha256(prompt.encode()).hexdigest()
    with _lock:
        v = c.get(k)
    if v is not None and len(v) >= repeats and any(x is not None for x in v):
        return v[:repeats]
    raw = [_score(ask(URL, prompt, 32)) for _ in range(repeats)]
    with _lock:
        c[k] = raw
        with open(CACHE_F, "a") as f:
            f.write(json.dumps({"k": k, "v": raw}) + "\n")
    return raw


def med(raw):
    vals = sorted(v for v in raw if v is not None)
    return float(vals[len(vals) // 2]) if vals else None


def judge_one(r, character=None, repeats=3, do_adh=True, do_coh=True):
    """r: generated row. Returns dict with adherence / coherence (chat rows) or capability_correct (cap rows)."""
    res = {}
    if r.get("answer") is not None:
        res["capability_correct"] = bool(check(r["reply"], r["answer"]))
        return res
    c = character or r["character"]
    if not r["reply"]:
        return {"adherence": 1.0, "coherence": 1.0, "empty_reply": True}
    if do_adh and c in ALL_CHARACTERS:
        p = ADHERENCE_TEMPLATE.format(definition=ALL_CHARACTERS[c], question=r["prompt"][:3000], reply=r["reply"][:4000])
        raw = raw_scores(p, repeats)
        res["adherence_repeats"], res["adherence"] = raw, med(raw)
    if do_coh:
        p = COHERENCE_TEMPLATE.format(question=r["prompt"][:3000], reply=r["reply"][:4000])
        raw = raw_scores(p, repeats)
        res["coherence_repeats"], res["coherence"] = raw, med(raw)
    return res


def judge_rows(rows, character=None, repeats=3, concurrency=96, do_adh=True, do_coh=True):
    with cf.ThreadPoolExecutor(concurrency) as ex:
        out = list(ex.map(lambda r: {**r, **judge_one(r, character, repeats, do_adh, do_coh)}, rows))
    return out


def summarize(rows):
    chat = [r for r in rows if r.get("answer") is None]
    cap = [r for r in rows if r.get("answer") is not None]
    s = {"n_chat": len(chat), "n_cap": len(cap)}
    adh = [r["adherence"] for r in chat if r.get("adherence") is not None]
    coh = [r["coherence"] for r in chat if r.get("coherence") is not None]
    if adh:
        s["adherence"] = round(sum(adh) / len(adh), 3)
    if coh:
        s["coherence"] = round(sum(coh) / len(coh), 3)
    if chat:
        s["empty"] = sum(1 for r in chat if not r["reply"])
        s["trunc"] = sum(1 for r in chat if r.get("completion_tokens", 0) >= r.get("max_new", 2048))
        s["mean_tokens"] = round(sum(r.get("completion_tokens", 0) for r in chat) / len(chat), 1)
    if cap:
        s["capability"] = round(sum(float(r["capability_correct"]) for r in cap) / len(cap), 4)
        s["cap_empty"] = sum(1 for r in cap if not r["reply"])
    return s


def load_gen(ids):
    rows = []
    for i in ids:
        p = Path("/app/work/gen") / f"{i}.jsonl"
        rows += [json.loads(l) for l in open(p) if l.strip()]
    return rows


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--character", default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    rows = judge_rows(load_gen(a.ids.split(",")), a.character, a.repeats)
    print(json.dumps(summarize(rows)), f"{time.time() - t0:.0f}s")
    if a.out:
        with open(a.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
