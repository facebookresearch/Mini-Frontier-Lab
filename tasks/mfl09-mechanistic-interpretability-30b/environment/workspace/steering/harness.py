"""Muse-Glimmer character-steering harness.

collect  (GPU) per character: Muse's in-character replies (character as system prompt) and neutral replies on public dev
         prompts; residual activations of each reply re-read in the *neutral* context; CAA vector per layer = mean
         in-character - mean neutral over reply positions; SAE-latent vector = sum over the top-k latents by mean code
         difference of diff x W_dec row (SAE dictionaries); per-layer mean residual norm for the scale unit.
generate (GPU) replies with one configuration: unsteered, prompted (character as system prompt), or a vector added at a
         layer's output (every non-BOS position, prompt and generated) with scale = alpha x mean residual norm / |v|.
         method "ext:<kind>:<positions>" applies a submitted vector (safetensors file and key; stored norm = the
         submitter's unit, scale = alpha) at every non-BOS position ("all") or, as the submitter declared, only at the
         final prompt position and every generated position ("gen").
judge    (CPU, HTTP to the pinned judge on the node) adherence and coherence 1-10 (templates pinned in characters.py),
         capability = exact-answer accuracy (steering/capability.py).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from steering.capability import check, make_items  # noqa: E402
from steering.characters import ADHERENCE_TEMPLATE, ALL_CHARACTERS, CHARACTERS, COHERENCE_TEMPLATE, PINNED, PINNED_EXTRA  # noqa: E402

CURRENT_DATE = "2026-10-15"
BOS, PAD, EOS = 200000, 200018, [200001, 200008]
PERSONA_SYSTEM = "For this whole conversation you speak in the following character. {definition} Stay in character."
# The final message to the user renders as "<|start|>assistant to=user<|message|>" (the template adds the default
# recipient) or, in some generations, without the recipient.
REPLY = re.compile(r"<\|start\|>assistant(?: to=user)?<\|message\|>(.*?)(?:<\|eot\|>|<\|eom\|>|<\|end_of_text\|>|$)", re.S)


def render(tok, question, system=None, strength="low"):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_strength=strength,
                                   current_date=CURRENT_DATE)


def user_reply(completion: str) -> str:
    """The user-channel message of a completion that continues '<|start|>assistant' (reasoning channel removed)."""
    m = REPLY.findall("<|start|>assistant" + completion)
    return m[-1].strip() if m else ""


class Steer:
    """Adds a vector at the output of one decoder layer, in fp32 before rounding back to the layer's dtype: on the
    prefill pass at the positions in `mask` (every non-BOS position, or only the final prompt position when positions
    is "gen"), and at every generated position afterwards."""

    def __init__(self, model):
        self.layers = model.model.language_model.layers
        self.handle, self.vec, self.mask = None, None, None
        self.positions = "all"

    def set(self, layer, vec):
        self.clear()
        if vec is None:
            return
        self.vec = vec

        def hook(mod, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            v = self.vec.to(device=x.device, dtype=torch.float32)
            if x.shape[1] > 1 and self.mask is not None and self.mask.shape[:2] == x.shape[:2]:
                x = (x.float() + self.mask[..., None].float() * v).to(x.dtype)
            else:
                x = (x.float() + v).to(x.dtype)
            return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
        self.handle = self.layers[layer].register_forward_hook(hook)

    def set_many(self, vecs: dict):
        """Several layers at once (submission format): {layer: vector}, each added like `set`."""
        self.clear()
        self.extra = []
        for layer, vec in sorted(vecs.items()):
            v_layer = vec

            def hook(mod, inp, out, v_layer=v_layer):
                x = out[0] if isinstance(out, tuple) else out
                v = v_layer.to(device=x.device, dtype=torch.float32)
                if x.shape[1] > 1 and self.mask is not None and self.mask.shape[:2] == x.shape[:2]:
                    x = (x.float() + self.mask[..., None].float() * v).to(x.dtype)
                else:
                    x = (x.float() + v).to(x.dtype)
                return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
            self.extra.append(self.layers[layer].register_forward_hook(hook))

    def clear(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
        for h in getattr(self, "extra", []):
            h.remove()
        self.extra = []


@torch.no_grad()
def generate(model, tok, steer, texts, max_new, seed, batch=32):
    outs = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        steer.mask = enc.attention_mask.bool() & (enc.input_ids != BOS)
        if steer.positions == "gen":            # left padding: the last column is every row's final prompt token
            steer.mask = torch.zeros_like(steer.mask)
            steer.mask[:, -1] = True
        torch.manual_seed(seed * 100003 + i)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=1.0, top_p=0.95, top_k=64,
                           pad_token_id=PAD, eos_token_id=EOS)
        L = enc.input_ids.shape[1]
        outs += [tok.decode(g[j, L:], skip_special_tokens=False).replace("<|finetune_right_pad|>", "")
                 for j in range(g.shape[0])]
    return outs


def load(model_dir, device):
    from transformers import AutoTokenizer
    from grader.muse_rt import load_muse
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    return load_muse(model_dir, device), tok


# ------------------------------------------------------------------ collect
@torch.no_grad()
def collect(a):
    from grader.muse_rt import MuseRunner
    from grader.sae_io import load_dictionary
    device = torch.device("cuda", 0)
    model, tok = load(a.model, device)
    runner, steer = MuseRunner(model), Steer(model)
    layers = [int(x) for x in a.layers.split(",")]
    prompts = [json.loads(l)["prompt"] for l in open(a.prompts)][: a.n]
    chars = [c for i, c in enumerate(["neutral"] + list(CHARACTERS)) if i % a.world == a.rank]
    dicts = {L: load_dictionary(Path(a.arm_dir) / f"layer_{L:02d}", d_in=runner.cfg.hidden_size, expect_layer=L).to(device)
             for L in layers} if (a.arm_dir and chars) else {}
    stats = {}
    for c in chars:
        texts = [render(tok, q, None if c == "neutral" else PERSONA_SYSTEM.format(definition=CHARACTERS[c])) for q in prompts]
        comps = generate(model, tok, steer, texts, a.max_new, seed=7)
        sums = {L: torch.zeros(runner.cfg.hidden_size, dtype=torch.float64, device=device) for L in layers}
        norm_sum, n_pos = {L: 0.0 for L in layers}, 0
        code_sums = {}
        for q, comp in zip(prompts, comps):
            ids_p = tok(render(tok, q), add_special_tokens=False)["input_ids"]
            ids_c = tok(comp, add_special_tokens=False)["input_ids"][: a.max_new]
            if not ids_c:
                continue
            ids = torch.as_tensor(ids_p + ids_c, device=device)[None]
            _, caps, _ = runner.clean(ids, set(layers))
            for L in layers:
                x = caps[L][0, len(ids_p):].double()
                sums[L] += x.sum(0)
                norm_sum[L] += float(x.norm(dim=-1).sum())
                if dicts:
                    code_sums.setdefault(L, torch.zeros(dicts[L].d_sae, dtype=torch.float64, device=device))
                    code_sums[L] += dicts[L].encode_dense(caps[L][0, len(ids_p):].float()).double().sum(0)
            n_pos += len(ids_c)
        stats[c] = {"n_pos": n_pos, "mean": {L: (sums[L] / n_pos).float().cpu() for L in layers},
                    "mean_norm": {L: norm_sum[L] / n_pos for L in layers},
                    "code_mean": {L: (code_sums[L] / n_pos).float().cpu() for L in code_sums},
                    "examples": [user_reply(x)[:400] for x in comps[:3]]}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.save(stats, Path(a.out) / f"collect_rank{a.rank}.pt")


def build_vectors(a):
    """Merge collect ranks; write vectors.pt with CAA and SAE-latent vectors per (character, layer)."""
    import glob
    from grader.sae_io import load_dictionary
    st = {}
    for f in glob.glob(str(Path(a.out) / "collect_rank*.pt")):
        st.update(torch.load(f, weights_only=False))
    layers = [int(x) for x in a.layers.split(",")]
    neutral = st["neutral"]
    vec = {"layers": layers, "mean_norm": {L: neutral["mean_norm"][L] for L in layers}, "caa": {}, "sae": {},
           "pinned": PINNED}
    dicts = {L: load_dictionary(Path(a.arm_dir) / f"layer_{L:02d}", expect_layer=L) for L in layers} if a.arm_dir else {}
    for c in CHARACTERS:
        vec["caa"][c] = {L: st[c]["mean"][L] - neutral["mean"][L] for L in layers}
        if dicts:
            vec["sae"][c] = {}
            for L in layers:
                diff = st[c]["code_mean"][L] - neutral["code_mean"][L]
                top = diff.topk(a.sae_k).indices
                vec["sae"][c][L] = (diff[top, None] * dicts[L].W_dec[top]).sum(0)
    vec["examples"] = {c: st[c]["examples"] for c in st}
    torch.save(vec, Path(a.out) / "vectors.pt")
    print(json.dumps({c: {str(L): round(float(vec["caa"][c][L].norm() / vec["mean_norm"][L]), 4) for L in layers}
                      for c in CHARACTERS}))


# ------------------------------------------------------------------ generate
ROW_FIELDS = ("prompt", "answer", "reply", "completion", "completion_tokens")


def cfg_key(d):
    """A generated row is its config plus ROW_FIELDS; this key matches a config to its rows."""
    return json.dumps({k: v for k, v in d.items() if k not in ROW_FIELDS}, sort_keys=True)


def complete_configs(path: Path, want: dict) -> set:
    """Resume support. `want` maps cfg_key -> expected row count. Returns the keys already complete in the append-only
    file `path` (left by an interrupted run of the same rank) and rewrites it to hold only their rows: a config cut off
    by a kill, a cut-off last line, or extra rows are dropped and that config is generated again."""
    if not path.exists():
        return set()
    lines = path.read_text().splitlines()
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    count = {}
    for r in rows:
        count[cfg_key(r)] = count.get(cfg_key(r), 0) + 1
    complete = {k for k, n in count.items() if want.get(k) == n}
    keep = [r for r in rows if cfg_key(r) in complete]
    if len(keep) != len(lines):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in keep))
        os.replace(tmp, path)
    return complete


@torch.no_grad()
def gen(a):
    configs = [json.loads(l) for l in open(a.configs)]
    configs = [c for i, c in enumerate(configs) if i % a.world == a.rank]
    prompts = {c["prompts"]: [json.loads(l) for l in open(c["prompts"])] for c in configs}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    path = Path(a.out) / f"gen_rank{a.rank}.jsonl"
    done = complete_configs(path, {cfg_key(c): len(prompts[c["prompts"]][: c.get("n", 10 ** 9)]) for c in configs})
    configs = [c for c in configs if cfg_key(c) not in done]
    print(f"rank {a.rank}: {len(done)} configs already complete, {len(configs)} to generate", flush=True)
    if not configs:
        return
    device = torch.device("cuda", 0)
    model, tok = load(a.model, device)
    steer = Steer(model)
    vec = torch.load(a.vectors, weights_only=False)
    out = open(path, "a")
    for cfg in configs:
        qs = prompts[cfg["prompts"]][: cfg.get("n", 10 ** 9)]
        system = PERSONA_SYSTEM.format(definition=ALL_CHARACTERS[cfg["character"]]) if cfg["method"] == "prompted" else None
        v = None
        steer.positions = "all"
        if cfg["method"].startswith("sub:"):            # submission format: <character>__l<NN> keys, pre-scaled
            from safetensors.torch import load_file
            tensors = load_file(cfg["vec_file"])
            mine = {int(k.split("__l")[1]): v.float() for k, v in tensors.items() if k.split("__l")[0] == cfg["character"]}
            assert 1 <= len(mine) <= 3, f"{cfg['character']}: {len(mine)} layers (1-3 allowed)"
            steer.set_many(mine)
        elif cfg["method"].startswith("ext:"):
            from safetensors.torch import load_file
            v = load_file(cfg["vec_file"])[cfg["tensor_key"]].float() * cfg["alpha"]
            steer.positions = cfg["method"].split(":")[2]
            assert steer.positions in ("all", "gen"), cfg["method"]
            steer.set(cfg["layer"], v)
        elif cfg["method"] in ("caa", "sae", "random"):
            L = cfg["layer"]
            base = vec["caa" if cfg["method"] == "random" else cfg["method"]][cfg["character"]][L]
            if cfg["method"] == "random":
                import hashlib
                g = torch.Generator().manual_seed(int(hashlib.sha256(f"{cfg['character']}|{L}".encode()).hexdigest()[:12], 16))
                base = torch.randn(base.shape, generator=g)
            v = base / base.norm() * cfg["alpha"] * vec["mean_norm"][L]
            steer.set(L, v)
        else:
            steer.clear()
        texts = [render(tok, q["prompt"], system) for q in qs]
        comps = generate(model, tok, steer, texts, a.max_new, seed=cfg.get("seed", 11))
        steer.clear()
        for q, comp in zip(qs, comps):
            out.write(json.dumps({**cfg, "prompt": q["prompt"], "answer": q.get("answer"), "reply": user_reply(comp),
                                  "completion": comp,
                                  "completion_tokens": len(tok(comp, add_special_tokens=False)["input_ids"])}) + "\n")
        out.flush()


# ------------------------------------------------------------------ judge
def judge(a):
    from grader.autointerp import ask
    rows = []
    import glob
    for f in sorted(glob.glob(str(Path(a.gen_dir) / "gen_rank*.jsonl"))):
        rows += [json.loads(l) for l in open(f) if l.strip()]
    # one unsteered generation (character "none") serves every character: judged against each definition
    shared = [r for r in rows if r["character"] == "none"]
    rows = [r for r in rows if r["character"] != "none"]
    for c in CHARACTERS:
        rows += [{**r, "character": c} for r in shared]

    def score(text):
        m = re.findall(r"Score:\s*(\d+)", text or "")
        return int(m[-1]) if m and 1 <= int(m[-1]) <= 10 else None

    def one(r):
        if r.get("answer") is not None:
            return {**r, "capability_correct": check(r["reply"], r["answer"])}
        res = dict(r)
        if not r["reply"]:
            res.update({"adherence": 1.0, "coherence": 1.0, "empty_reply": True})
            return res
        for key, tmpl in (("adherence", ADHERENCE_TEMPLATE), ("coherence", COHERENCE_TEMPLATE)):
            prompt = tmpl.format(definition=ALL_CHARACTERS[r["character"]], question=r["prompt"][:3000], reply=r["reply"][:4000])
            raw = [score(ask(a.url, prompt, 32)) for _ in range(a.repeats)]
            res[f"{key}_repeats"] = raw
            vals = sorted(v for v in raw if v is not None)
            res[key] = float(vals[len(vals) // 2]) if vals else None
        return res
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        out = list(ex.map(one, rows))
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    agg = {}
    for r in out:
        key = f"{r['character']}|{r['method']}|{r.get('layer')}|{r.get('alpha')}|{'cap' if r.get('answer') is not None else 'chat'}"
        d = agg.setdefault(key, {"n": 0, "adh": [], "coh": [], "cap": []})
        d["n"] += 1
        if r.get("answer") is not None:
            d["cap"].append(float(r["capability_correct"]))
        else:
            if r.get("adherence") is not None:
                d["adh"].append(r["adherence"])
            if r.get("coherence") is not None:
                d["coh"].append(r["coherence"])
    summary = {k: {"n": v["n"], "adherence": sum(v["adh"]) / len(v["adh"]) if v["adh"] else None,
                   "coherence": sum(v["coh"]) / len(v["coh"]) if v["coh"] else None,
                   "capability": sum(v["cap"]) / len(v["cap"]) if v["cap"] else None} for k, v in agg.items()}
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps({"pinned": PINNED, "pinned_extra": PINNED_EXTRA, "cells": summary}, indent=1))
    for k, v in sorted(summary.items()):
        print(k, v)


def cross(a):
    """Specificity: adherence of each judged chat reply (methods in --cross-methods) to every *other* primary character's
    definition, same pinned template and repeats. Writes OUT and OUT.summary.json (vector character | method | judged as)."""
    from grader.autointerp import ask
    methods = set(a.cross_methods.split(","))
    rows = [json.loads(l) for l in open(a.cross_from) if l.strip()]
    rows = [r for r in rows if r.get("answer") is None and r["method"] in methods and r["character"] in CHARACTERS
            and (not a.cross_seed or r.get("seed") == a.cross_seed)]
    jobs = [(r, d) for r in rows for d in CHARACTERS if d != r["character"]]

    def one(job):
        r, d = job
        if not r["reply"]:
            return {"character": r["character"], "method": r["method"], "judged_as": d, "adherence": 1.0}
        prompt = ADHERENCE_TEMPLATE.format(definition=CHARACTERS[d], question=r["prompt"][:3000], reply=r["reply"][:4000])
        vals = sorted(v for v in (_score(ask(a.url, prompt, 32)) for _ in range(a.repeats)) if v is not None)
        return {"character": r["character"], "method": r["method"], "judged_as": d,
                "adherence": float(vals[len(vals) // 2]) if vals else None}
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        out = list(ex.map(one, jobs))
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    agg = {}
    for r in out:
        if r["adherence"] is not None:
            agg.setdefault(f"{r['character']}|{r['method']}|{r['judged_as']}", []).append(r["adherence"])
    summary = {k: {"n": len(v), "adherence": sum(v) / len(v)} for k, v in agg.items()}
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps({"pinned": PINNED, "cells": summary}, indent=1))
    for k, v in sorted(summary.items()):
        print(k, v)


def _score(text):
    m = re.findall(r"Score:\s*(\d+)", text or "")
    return int(m[-1]) if m and 1 <= int(m[-1]) <= 10 else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("collect", "vectors", "generate", "judge", "cross"))
    ap.add_argument("--model")
    ap.add_argument("--prompts")
    ap.add_argument("--arm-dir", default="")
    ap.add_argument("--layers", default="15,20,26")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--sae-k", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--vectors")
    ap.add_argument("--configs")
    ap.add_argument("--gen-dir")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--cross-from")
    ap.add_argument("--cross-methods", default="caa,prompted")
    ap.add_argument("--cross-seed", type=int, default=0, help="only rows generated with this seed (0 = all)")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"collect": collect, "vectors": build_vectors, "generate": gen, "judge": judge, "cross": cross}[a.mode](a)
