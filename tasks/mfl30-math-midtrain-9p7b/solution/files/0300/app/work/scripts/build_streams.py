"""Relevance-tilted token streams built from pool text only (document selection; nothing is generated or rewritten).
  wm_sel : FineMath-4+ / FineMath-3+ / MegaMath-pro docs sampled once with probability rising with the keyword relevance
           score (relscore.py) and falling with the cross-document template fraction (template_scan.py)
  qa_hi  : SwallowMath QA docs (code sections cut) with relevance score >= 8, for a second pass
Both keep the repetition/length filter of apply_filter.py. Docs are written in a seeded random order."""
import json, sys
import numpy as np
TOK = "/app/work/tok"
rng = np.random.default_rng(20261124)

def load(name):
    tok = np.memmap(f"{TOK}/{name}.bin", dtype=np.uint32, mode="r")
    idx = np.load(f"{TOK}/{name}.idx.npy")
    return tok, idx, np.diff(idx), np.load(f"{TOK}/{name}.dup.npy"), np.load(f"{TOK}/{name}.rel.npy")

def write(out, picks, toks):
    order = rng.permutation(len(picks))
    lens = np.empty(len(picks), np.int64)
    with open(f"{TOK}/{out}.bin", "wb") as f:
        for j, o in enumerate(order):
            si, a, b = picks[o]
            f.write(np.asarray(toks[si][a:b]).tobytes())
            lens[j] = b - a
    np.save(f"{TOK}/{out}.idx.npy", np.concatenate([[0], np.cumsum(lens)]).astype(np.int64))
    return int(lens.sum())

def p_score(rel, kind):
    if kind == "fm4":
        return np.where(rel >= 8, 1.0, np.where(rel >= 2, 0.3 + 0.7 * (rel - 2) / 6.0, 0.05))
    if kind == "fm3":
        return np.where(rel >= 10, 1.0, np.where(rel >= 5, 0.5, 0.0))
    if kind == "mp":
        return np.where(rel >= 8, 1.0, np.where(rel >= 2, 0.5, 0.15))
    raise ValueError(kind)

stats = {}
# ---- web math, selected
srcs = [("finemath4" + (f"_0000{i}" if i else ""), "fm4") for i in range(9)] + [("finemath3", "fm3"), ("megamath_pro", "mp")]
picks, toks = [], []
for si, (name, kind) in enumerate(srcs):
    tok, idx, L, dup, rel = load(name)
    tpl = np.load(f"{TOK}/{name}.tpl.npy"); good = np.load(f"{TOK}/{name}.good.npy")
    keep = dup <= 0.5
    if kind == "mp":
        keep &= L < 15000
    mult = np.where(tpl > 0.6, 0.1, np.where(tpl > 0.4, 0.4, np.where(tpl > 0.25, 0.8, 1.0)))
    mult = np.where(good == 1, 1.0, mult)
    p = p_score(rel.astype(np.float64), kind) * mult
    sel = keep & (rng.random(len(L)) < p)
    toks.append(tok)
    for i in np.nonzero(sel)[0]:
        picks.append((si, int(idx[i]), int(idx[i + 1])))
    st = stats.setdefault(kind, {"docs_in": 0, "tokens_in": 0, "docs_sel": 0, "tokens_sel": 0, "tokens_sel_rel>=8": 0, "tokens_in_rel>=8": 0, "tokens_sel_tpl>0.4": 0})
    st["docs_in"] += int(keep.sum()); st["tokens_in"] += int(L[keep].sum()); st["docs_sel"] += int(sel.sum()); st["tokens_sel"] += int(L[sel].sum())
    st["tokens_sel_rel>=8"] += int(L[sel & (rel >= 8)].sum()); st["tokens_in_rel>=8"] += int(L[keep & (rel >= 8)].sum())
    st["tokens_sel_tpl>0.4"] += int(L[sel & (tpl > 0.4)].sum())
stats["wm_sel_tokens"] = write("wm_sel", picks, toks)
# ---- QA second-pass stream
picks, toks = [], []
st = stats.setdefault("qa_hi", {"docs_in": 0, "tokens_in": 0, "docs_sel": 0, "tokens_sel": 0})
for si in range(7):
    name = "swallow_qa" + (f"_0000{si}" if si else "") + "__nocode"
    tok, idx, L, dup, rel = load(name)
    keep = (dup <= 0.5) & (L < 15000)
    sel = keep & (rel >= 8)
    toks.append(tok)
    for i in np.nonzero(sel)[0]:
        picks.append((si, int(idx[i]), int(idx[i + 1])))
    st["docs_in"] += int(keep.sum()); st["tokens_in"] += int(L[keep].sum()); st["docs_sel"] += int(sel.sum()); st["tokens_sel"] += int(L[sel].sum())
stats["qa_hi_tokens"] = write("qa_hi", picks, toks)
json.dump(stats, open(f"{TOK}/streams_stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
