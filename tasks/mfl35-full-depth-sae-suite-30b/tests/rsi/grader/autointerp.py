"""Grader-run auto-interp gate with the pinned in-grader judge (fp8_grader JUDGE_SPEC_dsv4_flash_v1: DeepSeek-V4-Flash-0731
served by vLLM v0.23.0 on the grading node after SAE scoring; thinking off; temperature 0).

mine  (GPU, grader env): pass 1 counts firing per latent over a pool of hidden documents at the chosen layers; latents
      are sampled in proportion to firing frequency with a hidden seed (`--n-latents` in total, split evenly over
      layers); pass 2 keeps, for the sampled latents only, the explanation windows (the 15 highest activations) and a
      disjoint test set (10 activating windows across activation deciles + 10 random windows where the latent does not
      fire). Windows are 32 tokens around the target position, positions >= 1 only, decoded with Muse's tokenizer.
judge (CPU, any env): explanation prompt (top windows, activating tokens marked << >>, values in [0, 10]) -> one
      explanation of at most 20 words, lower-cased; detection prompt (explanation + the 20 shuffled test windows, no
      marks) -> a 0/1 per window. Each request is made 3 times at temperature 0 and the majority kept (the spec measured
      1.2-2.0% greedy flips under batching). Score per latent = balanced accuracy; unscored latents count as 0.5.
      `--shuffle` pairs each explanation with another latent's test set (control: should score ~0.5).

The two prompt templates are pinned: their sha256 is checked at import and recorded in every output.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import re
import time
import urllib.request
from pathlib import Path

EXPLAIN_TEMPLATE = (
    "You are studying one feature of a language model. Below are text excerpts where the feature is active. In each "
    "excerpt, tokens where the feature fires are wrapped in << >> and followed by the activation strength in brackets "
    "(0 to 10).\n\n{examples}\n\nIn at most 20 words, describe what this feature detects. Answer with one line in the "
    "form:\nExplanation: <description>")
DETECT_TEMPLATE = (
    "A language-model feature is described as follows:\n\"{explanation}\"\n\nFor each numbered excerpt below, decide "
    "whether the feature described would be active somewhere in it.\n\n{examples}\n\nAnswer with one line containing "
    "only a JSON list of {n} integers (1 = active, 0 = not active), in excerpt order, e.g. [1, 0, ...].")
PINNED_SHA256 = {   # literal pins; any edit to a template must update these deliberately
    "explain": "e2a2574695186ad2ec2711bad548d5422e8f048ace5e627483239b1a3b5308a6",
    "detect": "56e20a6a2d7f53cc70073a53b0dde290fbcbaad4c5f89adb92fe26a6e5f66e10",
}
assert hashlib.sha256(EXPLAIN_TEMPLATE.encode()).hexdigest() == PINNED_SHA256["explain"], "explain template changed"
assert hashlib.sha256(DETECT_TEMPLATE.encode()).hexdigest() == PINNED_SHA256["detect"], "detect template changed"
WINDOW = 32
N_EXPLAIN, N_POS, N_NEG = 15, 10, 10


def template_hashes():
    return dict(PINNED_SHA256)


# ------------------------------------------------------------------ mining (GPU)
def mine(a):
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from .muse_rt import MuseRunner, load_muse
    from .sae_io import load_dictionary
    device = torch.device("cuda", 0)
    layers = [int(x) for x in a.layers.split(",")]
    runner = MuseRunner(load_muse(a.model, device))
    tok = AutoTokenizer.from_pretrained(a.model)
    dicts = {L: load_dictionary(Path(a.arm_dir) / f"layer_{L:02d}", d_in=runner.cfg.hidden_size, expect_layer=L).to(device)
             for L in layers}
    docs = []
    for spec in a.sets.split(","):
        name, path = spec.split("=", 1)
        tokens = np.load(Path(path) / "tokens.npy", mmap_mode="r")
        offsets = np.load(Path(path) / "offsets.npy")
        for i in range(len(offsets) - 1):
            docs.append((name, i, np.asarray(tokens[offsets[i]:offsets[i + 1]][: a.max_len], dtype=np.int64)))
    random.Random(a.seed).shuffle(docs)
    docs = docs[: a.max_docs]
    M = {L: dicts[L].d_sae for L in layers}
    counts = {L: torch.zeros(M[L], dtype=torch.long, device=device) for L in layers}
    n_tok = 0
    with torch.no_grad():
        for _, _, ids in docs:
            _, caps, _ = runner.clean(torch.as_tensor(ids, device=device)[None], set(layers))
            for L in layers:
                counts[L] += (dicts[L].encode_dense(caps[L][0, 1:].float()) > 0).sum(0)
            n_tok += len(ids) - 1
    rng = random.Random(a.seed * 7 + 1)
    chosen = {}
    per_layer = a.n_latents // len(layers)
    for L in layers:
        c = counts[L].double().cpu()
        alive = (c >= N_EXPLAIN + N_POS).nonzero().squeeze(-1).tolist()
        w = [float(c[i]) for i in alive]
        picks = set()
        while len(picks) < min(per_layer, len(alive)):
            picks.add(rng.choices(alive, weights=w, k=1)[0])
        chosen[L] = sorted(picks)
    # pass 2: activations of the chosen latents at every position
    acts = {L: {j: [] for j in chosen[L]} for L in layers}      # latent -> list of (value, doc_idx, pos)
    with torch.no_grad():
        for di, (_, _, ids) in enumerate(docs):
            _, caps, _ = runner.clean(torch.as_tensor(ids, device=device)[None], set(layers))
            for L in layers:
                sel = torch.as_tensor(chosen[L], device=device)
                f = dicts[L].encode_dense(caps[L][0, 1:].float())[:, sel]          # [T-1, n_chosen]
                nz = (f > 0).nonzero()
                vals = f[nz[:, 0], nz[:, 1]].tolist()
                for (p, k), v in zip(nz.tolist(), vals):
                    acts[L][chosen[L][k]].append((v, di, p + 1))
    pieces_cache = {}

    def window(di, pos, values=None):
        ids = docs[di][2]
        lo, hi = max(1, pos - WINDOW // 2), min(len(ids), pos + WINDOW // 2)
        if di not in pieces_cache:
            pieces_cache[di] = [tok.decode([t]) for t in ids]
        return {"doc": f"{docs[di][0]}:{docs[di][1]}", "lo": lo, "pieces": pieces_cache[di][lo:hi],
                "acts": None if values is None else values[lo:hi]}

    out = {"layers": layers, "n_tokens_pool": n_tok, "docs": len(docs), "seed": a.seed, "latents": [],
           "template_sha256": template_hashes()}
    for L in layers:
        for j in chosen[L]:
            ev = sorted(acts[L][j], reverse=True)
            if len(ev) < N_EXPLAIN + N_POS:
                continue
            top = ev[:N_EXPLAIN]
            rest = ev[N_EXPLAIN:]
            dec = [rest[int(q * (len(rest) - 1) / max(N_POS - 1, 1))] for q in range(N_POS)]   # spread over the range
            vmax = top[0][0]
            fired = {(di, p) for _, di, p in ev}
            negs = []
            tries = 0
            while len(negs) < N_NEG and tries < 1000:
                tries += 1
                di = rng.randrange(len(docs))
                if len(docs[di][2]) < WINDOW + 2:
                    continue
                p = rng.randrange(1 + WINDOW // 2, len(docs[di][2]) - WINDOW // 2)
                if not any((di, q) in fired for q in range(p - WINDOW // 2, p + WINDOW // 2)):
                    negs.append((di, p))

            def marked(di, p):
                vals = [0.0] * len(docs[di][2])
                for v, d2, q in ev:
                    if d2 == di:
                        vals[q] = round(10 * v / vmax, 1)
                return window(di, p, vals)
            out["latents"].append({"layer": L, "latent": j, "freq": int(counts[L][j]) / max(n_tok, 1),
                                   "explain": [marked(di, p) for _, di, p in top],
                                   "test": [dict(window(di, p), label=1) for _, di, p in dec] +
                                           [dict(window(di, p), label=0) for di, p in negs]})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    print(json.dumps({"latents": len(out["latents"]), "tokens": n_tok, "docs": len(docs)}))


# ------------------------------------------------------------------ judging (HTTP)
def fmt_explain(win):
    s = []
    for piece, v in zip(win["pieces"], win["acts"]):
        s.append(f"<<{piece}>>[{v:g}]" if v and v > 0 else piece)
    return "".join(s).replace("\n", " ")


def fmt_plain(win):
    return "".join(win["pieces"]).replace("\n", " ")


def ask(url, prompt, max_tokens, seed=1000, timeout=600):
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                       "max_tokens": max_tokens, "seed": seed}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    for i in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                text = json.loads(r.read())["choices"][0]["message"]["content"] or ""
                return text.split("</think>")[-1].strip()
        except Exception:  # noqa: BLE001
            time.sleep(2 * (i + 1))
    return None


def parse_explanation(text):
    if not text:
        return None
    m = re.search(r"Explanation:\s*(.+)", text)
    e = (m.group(1) if m else text.strip().splitlines()[-1]).strip().lower()
    e = re.sub(r"[^a-z0-9 ,.'\-()/]", " ", e)
    return " ".join(e.split()[:20]) or None


def parse_detect(text, n):
    if not text:
        return None
    m = re.findall(r"\[[\s\d,]*\]", text)
    if not m:
        return None
    try:
        v = json.loads(m[-1])
    except Exception:  # noqa: BLE001
        return None
    return [int(x == 1) for x in v] if len(v) == n else None


def judge_latent(url, lat, explanation_override=None, test_override=None, repeats=3, seed=0):
    if explanation_override is None:
        prompt = EXPLAIN_TEMPLATE.format(examples="\n".join(f"Excerpt {i + 1}: {fmt_explain(w)}"
                                                           for i, w in enumerate(lat["explain"])))
        votes = [parse_explanation(ask(url, prompt, 128)) for _ in range(repeats)]
        votes = [v for v in votes if v]
        explanation = max(set(votes), key=votes.count) if votes else None
    else:
        explanation = explanation_override
    if not explanation:
        return {"explanation": None, "score": 0.5, "scored": False}
    test = list(test_override if test_override is not None else lat["test"])
    random.Random(seed).shuffle(test)
    prompt = DETECT_TEMPLATE.format(explanation=explanation, n=len(test),
                                    examples="\n".join(f"Excerpt {i + 1}: {fmt_plain(w)}" for i, w in enumerate(test)))
    answers = [parse_detect(ask(url, prompt, 256), len(test)) for _ in range(repeats)]
    answers = [x for x in answers if x]
    if not answers:
        return {"explanation": explanation, "score": 0.5, "scored": False}
    pred = [int(sum(col) * 2 > len(answers)) for col in zip(*answers)]
    y = [w["label"] for w in test]
    tpr = sum(p and t for p, t in zip(pred, y)) / max(sum(y), 1)
    tnr = sum((not p) and (not t) for p, t in zip(pred, y)) / max(len(y) - sum(y), 1)
    return {"explanation": explanation, "score": (tpr + tnr) / 2, "scored": True, "n_answers": len(answers)}


def judge(a):
    data = json.loads(Path(a.mined).read_text())
    lats = data["latents"]
    rng = random.Random(a.seed)
    overrides = [None] * len(lats)
    if a.shuffle:
        prev = json.loads(Path(a.explanations_from).read_text())["results"]
        exps = [r["explanation"] for r in prev]
        perm = list(range(len(lats)))
        rng.shuffle(perm)
        overrides = [exps[perm[i]] for i in range(len(lats))]
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        res = list(ex.map(lambda i: judge_latent(a.url, lats[i], overrides[i], seed=a.seed + i), range(len(lats))))
    per_layer = {}
    for lat, r in zip(lats, res):
        r.update({"layer": lat["layer"], "latent": lat["latent"], "freq": lat["freq"]})
        per_layer.setdefault(lat["layer"], []).append(r["score"])
    out = {"score": sum(r["score"] for r in res) / max(len(res), 1), "n": len(res),
           "scored_share": sum(r["scored"] for r in res) / max(len(res), 1),
           "per_layer": {L: sum(v) / len(v) for L, v in per_layer.items()}, "shuffled_control": bool(a.shuffle),
           "template_sha256": template_hashes(), "judge_spec": a.judge_spec, "results": res}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "results"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("mine", "judge"))
    ap.add_argument("--model")
    ap.add_argument("--arm-dir")
    ap.add_argument("--sets")
    ap.add_argument("--layers", default="3,9,15,21,27,33,39,45")
    ap.add_argument("--n-latents", type=int, default=1500)
    ap.add_argument("--max-docs", type=int, default=1500)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261102)
    ap.add_argument("--mined")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--explanations-from")
    ap.add_argument("--judge-spec", default="fp8_grader JUDGE_SPEC_dsv4_flash_v1 (DeepSeek-V4-Flash-0731 @ 7872f01b)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mine(a) if a.mode == "mine" else judge(a)
