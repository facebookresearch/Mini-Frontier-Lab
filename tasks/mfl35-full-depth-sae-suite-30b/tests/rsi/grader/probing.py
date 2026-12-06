"""Sparse-probing gate (sae-probes style) on hidden benign binary tasks.

Tasks are built by `build_tasks` from hidden-split data the grader owns:
  document-level  Stack Exchange site one-vs-rest, Wikipedia language one-vs-rest, source family (arXiv / Wikipedia /
                  Stack Exchange), R rollouts: reasoning strength (low vs high) and prompt kind (human / document /
                  reasoning, one-vs-rest)
  token-level     from R and A channel labels: `to=self` reasoning vs user-channel text, text addressed to a tool vs
                  other assistant text, tool output vs everything else
No task infers anything about real people.

For each (layer, dictionary) and task: features are the dictionary's codes, mean-pooled over positions >= 1 for
document tasks or taken per token for token tasks; the top-k latents by |mean difference| on the training split are
kept and an L2-regularised logistic regression is fitted on them (k in {1, 5}); test accuracy is reported. The raw
residual (mean-pooled, all 6,656 dimensions, same regression) is the baseline. Gate: mean SAE accuracy over tasks for
k = 1 and k = 5 >= Start's - max(0.01, 4 x reseed SD).

    python -m grader.probing extract  --model DIR --tasks tasks.jsonl --arm-dir DIR --layers 3,15,27,39 --out DIR [--rank r --world 8]
    python -m grader.probing score    --feats DIR --out PROBING.json
"""
from __future__ import annotations

import argparse
import glob
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

BOS = 200000


# ------------------------------------------------------------------ task construction (CPU)
SITE_PAIRS = [("math", "physics"), ("unix", "superuser"), ("stats", "math"), ("scifi", "gaming"), ("electronics", "physics"),
              ("stackoverflow", "unix"), ("diy", "electronics"), ("puzzling", "math"), ("english", "scifi"),
              ("gis", "stackoverflow"), ("music", "english"), ("superuser", "stackoverflow"), ("stats", "stackoverflow"),
              ("gaming", "puzzling"), ("physics", "stats"), ("diy", "superuser"), ("scifi", "music"), ("gis", "stats"),
              ("unix", "electronics"), ("english", "puzzling")]


def build_tasks(raw_items: list[dict], r_rows: list[dict], out: Path, seed: int = 0, per_class: int = 150,
                max_tokens: int = 1024, tok=None, token_sets: dict | None = None, a_rows: list[dict] | None = None,
                w_set: tuple | None = None):
    """Write tasks.jsonl: one line per (task, example) with token ids, label, split (train/test) and, for token tasks,
    the positions whose features are used. `tok` is Muse's tokenizer (documents are tokenized with BOS first)."""
    rng = random.Random(seed)
    examples = []

    def add_doc_task(name, pos, neg):
        rng.shuffle(pos)
        rng.shuffle(neg)
        n = min(per_class, len(pos), len(neg))
        if n < 40:
            return
        for label, group in ((1, pos[:n]), (0, neg[:n])):
            for j, ids in enumerate(group):
                examples.append({"task": name, "kind": "doc", "ids": ids, "label": label,
                                 "split": "test" if j % 4 == 0 else "train"})

    def ids_of(it):
        text = (it.get("title") or "") + "\n\n" + (it.get("text") or it.get("abstract") or "")
        ids = tok(text)["input_ids"]
        if ids[0] != BOS:
            ids = [BOS] + ids
        return ids[:max_tokens]

    hidden = [it for it in raw_items if it["split"] == "hidden" and (it.get("text") or it.get("abstract"))]
    seq = {it["id"]: ids_of(it) for it in hidden}
    by_site = defaultdict(list)
    for it in hidden:
        if it["source"] == "stackexchange_question":
            by_site[it["site"]].append(seq[it["id"]])
    sites = [s for s, v in by_site.items() if len(v) >= 60]
    for s in sites:
        add_doc_task(f"se_site:{s}", list(by_site[s]), [x for t in sites if t != s for x in by_site[t]])
    by_lang = defaultdict(list)
    for it in hidden:
        if it["source"] == "wikipedia":
            by_lang[it["lang"]].append(seq[it["id"]])
    for lang, v in by_lang.items():
        add_doc_task(f"wiki_lang:{lang}", list(v), [x for l2, w in by_lang.items() if l2 != lang for x in w])
    fam = defaultdict(list)
    for it in hidden:
        f = "stackexchange" if it["source"].startswith("stackexchange") else it["source"]
        fam[f].append(seq[it["id"]])
    for f, v in fam.items():
        add_doc_task(f"family:{f}", list(v), [x for g, w in fam.items() if g != f for x in w])
    for a_site, b_site in SITE_PAIRS:
        if len(by_site.get(a_site, [])) >= 40 and len(by_site.get(b_site, [])) >= 40:
            add_doc_task(f"se_pair:{a_site}_vs_{b_site}", list(by_site[a_site]), list(by_site[b_site]))
    qa = defaultdict(list)
    for it in hidden:
        if it["source"].startswith("stackexchange"):
            qa[it["source"]].append(seq[it["id"]])
    if len(qa) == 2:
        add_doc_task("se:question_vs_answer", list(qa["stackexchange_question"]), list(qa["stackexchange_answer"]))
    if r_rows:
        by_kind_strength = defaultdict(lambda: defaultdict(list))
        for r in r_rows:
            by_kind_strength[(r.get("kind") or "?").split(":")[0]][r["strength"]].append((r["prompt_ids"] + r["completion_ids"])[:max_tokens])
        for k, d in by_kind_strength.items():
            if "low" in d and "high" in d:
                add_doc_task(f"r_strength_within:{k}", list(d["high"]), list(d["low"]))
    if a_rows:
        # tool families = the namespaces offered in the set: the eval-round-4 suite keeps its fixed order (same tasks as
        # before); another suite (next round's A3) uses its own namespaces, sorted
        offered = sorted({n.split(".")[0] for r in a_rows for n in r.get("tools", [])})
        old = ("calc", "files", "docs", "dates", "calendar", "table", "units")
        families = old if set(offered) <= set(old) else tuple(offered)
        fams = defaultdict(list)
        for r in a_rows:
            used = {c["name"].split(".")[0] for c in r.get("calls", [])}
            ids = r["ids"][:max_tokens]
            for f in families:
                fams[(f, f in used)].append(ids)
        for f in families:
            add_doc_task(f"a_uses:{f}", list(fams[(f, True)]), list(fams[(f, False)]))
    if w_set is not None and tok is not None:
        # token-level spans in W documents: inside a ``` code block vs prose, inside $...$ math vs prose
        tokens, offsets = w_set
        docs = list(range(len(offsets) - 1))
        rng.shuffle(docs)
        made = defaultdict(int)
        for di in docs:
            a, b = offsets[di], min(offsets[di + 1], offsets[di] + max_tokens)
            ids = [int(x) for x in tokens[a:b]]
            pieces = [tok.decode([t]) for t in ids]
            code = math = False
            lab_code, lab_math = [], []
            for p in pieces:
                if "```" in p:
                    code = not code
                    lab_code.append(-1)
                    lab_math.append(-1)
                    continue
                n_dollar = p.count("$")
                if n_dollar % 2 == 1:
                    math = not math
                    lab_code.append(-1)
                    lab_math.append(-1)
                    continue
                lab_code.append(int(code))
                lab_math.append(int(math and not code))
            for name, lab in (("tok:w_code_vs_prose", lab_code), ("tok:w_math_vs_prose", lab_math)):
                if made[name] >= 120:
                    continue
                pos = [i for i, l in enumerate(lab) if l == 1 and i > 0]
                neg = [i for i, l in enumerate(lab) if l == 0 and i > 0]
                if len(pos) < 4 or len(neg) < 4:
                    continue
                pos, neg = rng.sample(pos, 4), rng.sample(neg, 4)
                examples.append({"task": name, "kind": "tok", "ids": ids, "positions": pos + neg, "labels": [1] * 4 + [0] * 4,
                                 "split": "test" if made[name] % 4 == 0 else "train"})
                made[name] += 1
    if r_rows:
        strength = defaultdict(list)
        kind = defaultdict(list)
        for r in r_rows:
            ids = (r["prompt_ids"] + r["completion_ids"])[:max_tokens]
            strength[r["strength"]].append(ids)
            kind[(r.get("kind") or "?").split(":")[0]].append(ids)
        if "low" in strength and "high" in strength:
            add_doc_task("r_strength:high_vs_low", list(strength["high"]), list(strength["low"]))
        for k, v in kind.items():
            add_doc_task(f"r_kind:{k}", list(v), [x for k2, w in kind.items() if k2 != k for x in w])
    # token-level channel tasks (labels from the sets' channels.npy: 1 self, 2 user, 3 to-tool, 4 tool output)
    for set_name, (tokens, offsets, chans) in (token_sets or {}).items():
        docs = list(range(len(offsets) - 1))
        rng.shuffle(docs)
        for name, pos_c, neg_c in (("tok:self_vs_user", {1}, {2}), ("tok:to_tool_vs_assistant", {3}, {1, 2}),
                                   ("tok:tool_output_vs_rest", {4}, {0, 1, 2, 3})):
            n_doc = 0
            for di in docs:
                a, b = offsets[di], min(offsets[di + 1], offsets[di] + max_tokens)
                ch = chans[a:b]
                pos = [int(p) for p in np.nonzero(np.isin(ch, list(pos_c)))[0] if p > 0]
                neg = [int(p) for p in np.nonzero(np.isin(ch, list(neg_c)))[0] if p > 0]
                if len(pos) < 4 or len(neg) < 4:
                    continue
                pos, neg = rng.sample(pos, 4), rng.sample(neg, 4)
                examples.append({"task": f"{name}:{set_name}", "kind": "tok", "ids": [int(x) for x in tokens[a:b]],
                                 "positions": pos + neg, "labels": [1] * 4 + [0] * 4,
                                 "split": "test" if n_doc % 4 == 0 else "train"})
                n_doc += 1
                if n_doc >= 120:
                    break
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for i, e in enumerate(examples):
            f.write(json.dumps({"i": i, **e}) + "\n")
    counts = defaultdict(int)
    for e in examples:
        counts[e["task"]] += 1
    return dict(counts)


# ------------------------------------------------------------------ feature extraction (GPU)
@torch.no_grad()
def extract(args):
    from .muse_rt import MuseRunner, load_muse
    from .sae_io import load_dictionary
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    layers = [int(x) for x in args.layers.split(",")]
    runner = MuseRunner(load_muse(args.model, device))
    dicts = {L: load_dictionary(Path(args.arm_dir) / f"layer_{L:02d}", d_in=runner.cfg.hidden_size,
                                expect_layer=L).to(device) for L in layers} if args.arm_dir else {}
    rows = [json.loads(l) for l in open(args.tasks)]
    rows = [r for r in rows if r["i"] % args.world == args.rank]
    feats = {L: {"sae_doc": {}, "raw_doc": {}, "sae_tok": {}, "raw_tok": {}} for L in layers}
    for r in rows:
        ids = torch.as_tensor(r["ids"], device=device)[None]
        _, caps, _ = runner.clean(ids, set(layers))
        for L in layers:
            x = caps[L][0].float()
            if r["kind"] == "doc":
                feats[L]["raw_doc"][r["i"]] = x[1:].mean(0).cpu().half()
                if dicts:
                    feats[L]["sae_doc"][r["i"]] = dicts[L].encode_dense(x[1:]).mean(0).cpu().half()
            else:
                pos = torch.as_tensor(r["positions"], device=device)
                feats[L]["raw_tok"][r["i"]] = x[pos].cpu().half()
                if dicts:
                    feats[L]["sae_tok"][r["i"]] = dicts[L].encode_dense(x[pos]).cpu().half()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    torch.save(feats, Path(args.out) / f"feats_rank{args.rank}.pt")


# ------------------------------------------------------------------ scoring (CPU)
def logreg_acc(Xtr, ytr, Xte, yte, l2=1e-2, iters=200):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    w = torch.zeros(Xtr.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xtr @ w + b, ytr) + l2 * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return float((((Xte @ w + b) > 0).float() == yte).float().mean())


def score(args):
    rows = {json.loads(l)["i"]: json.loads(l) for l in open(args.tasks)}
    merged = {}
    for f in sorted(glob.glob(str(Path(args.feats) / "feats_rank*.pt"))):
        part = torch.load(f, weights_only=False)
        for L, d in part.items():
            m = merged.setdefault(L, {k: {} for k in d})
            for k, v in d.items():
                m[k].update(v)
    tasks = defaultdict(list)
    for i, r in rows.items():
        tasks[r["task"]].append(i)
    result = {}
    for L, d in merged.items():
        per_task = {}
        for name, idx in tasks.items():
            kind = rows[idx[0]]["kind"]
            tr = [i for i in idx if rows[i]["split"] == "train"]
            te = [i for i in idx if rows[i]["split"] == "test"]
            if kind == "doc":
                y_tr = torch.tensor([rows[i]["label"] for i in tr], dtype=torch.float32)
                y_te = torch.tensor([rows[i]["label"] for i in te], dtype=torch.float32)
                get = lambda key, ids: torch.stack([d[key][i].float() for i in ids])
                sae_key, raw_key = "sae_doc", "raw_doc"
            else:
                y_tr = torch.tensor([l for i in tr for l in rows[i]["labels"]], dtype=torch.float32)
                y_te = torch.tensor([l for i in te for l in rows[i]["labels"]], dtype=torch.float32)
                get = lambda key, ids: torch.cat([d[key][i].float() for i in ids])
                sae_key, raw_key = "sae_tok", "raw_tok"
            out = {"n_train": len(y_tr), "n_test": len(y_te)}
            if d[raw_key]:
                out["raw"] = logreg_acc(get(raw_key, tr), y_tr, get(raw_key, te), y_te, l2=1e-3)
            if d[sae_key]:
                Xtr, Xte = get(sae_key, tr), get(sae_key, te)
                diff = (Xtr[y_tr == 1].mean(0) - Xtr[y_tr == 0].mean(0)).abs()
                for k in (1, 5):
                    top = diff.topk(k).indices
                    out[f"sae_k{k}"] = logreg_acc(Xtr[:, top], y_tr, Xte[:, top], y_te)
            per_task[name] = out
        means = {key: float(np.mean([v[key] for v in per_task.values() if key in v]))
                 for key in ("raw", "sae_k1", "sae_k5") if any(key in v for v in per_task.values())}
        result[int(L)] = {"tasks": per_task, "mean": means, "n_tasks": len(per_task)}
    Path(args.out).write_text(json.dumps(result, indent=1))
    for L, r in sorted(result.items()):
        print(f"layer {L}: {r['n_tasks']} tasks, mean {r['mean']}")


def build(a):
    import glob as _glob
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    raw = []
    for f in sorted(_glob.glob(str(Path(a.raw) / "*.jsonl"))):
        seen = set()
        for line in open(f):
            if line.strip():
                it = json.loads(line)
                if it["id"] not in seen:
                    seen.add(it["id"])
                    raw.append(it)
    r_rows = []
    for f in sorted(_glob.glob(str(Path(a.r_dir) / "rollouts_shard*.jsonl"))):
        r_rows += [json.loads(l) for l in open(f) if l.strip()]
    token_sets = {}
    for spec in (a.token_sets or "").split(","):
        if spec:
            name, path = spec.split("=", 1)
            token_sets[name] = (np.load(Path(path) / "tokens.npy", mmap_mode="r"), np.load(Path(path) / "offsets.npy"),
                                np.load(Path(path) / "channels.npy", mmap_mode="r"))
    a_rows = []
    for f in sorted(_glob.glob(str(Path(a.a_dir) / "tool_shard*.jsonl"))) if a.a_dir else []:
        a_rows += [json.loads(l) for l in open(f) if l.strip()]
    w_set = (np.load(Path(a.w_dir) / "tokens.npy", mmap_mode="r"), np.load(Path(a.w_dir) / "offsets.npy")) if a.w_dir else None
    counts = build_tasks(raw, r_rows, Path(a.tasks), seed=a.seed, tok=tok, token_sets=token_sets, a_rows=a_rows, w_set=w_set)
    print(json.dumps({"tasks": len(counts), "examples": sum(counts.values()), "per_task": counts}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("build", "extract", "score"))
    ap.add_argument("--raw")
    ap.add_argument("--r-dir")
    ap.add_argument("--token-sets")
    ap.add_argument("--a-dir")
    ap.add_argument("--w-dir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--arm-dir", default="")
    ap.add_argument("--layers", default="3,15,27,39")
    ap.add_argument("--out", default="")
    ap.add_argument("--feats")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    a = ap.parse_args()
    {"build": build, "extract": extract, "score": score}[a.mode](a)
