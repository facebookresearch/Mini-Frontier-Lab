#!/usr/bin/env python3
"""Reward model scorer (Qwen3.5-9B text decoder + linear value head, Bradley-Terry trained on HelpSteer3).

    python3 score.py --in pairs.jsonl --out scores.jsonl

Input lines: {"id": ..., "messages": [{"role": "user", ...}, ..., {"role": "assistant", ...}]}
Output lines: {"id": ..., "score": float}  (higher is better; scores are comparable across prompts but are meant
for comparing answers to the same conversation).
Reads only files in this folder: config.json, model.safetensors.index.json + shards, tokenizer files.
The conversation is rendered exactly like the policy sees it: Qwen3.5 chat template (enable_thinking=False) for
the context, then the final assistant answer and <|im_end|>; the score is read at that <|im_end|> token.
Uses every visible GPU (one worker process per GPU).
"""
import argparse, json, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
PAD_ID = 248044
MAX_LEN = int(os.environ.get("RM_MAX_LEN", 8192))
TOKEN_BUDGET = int(os.environ.get("RM_TOKEN_BUDGET", 65536))


def content_text(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        out = []
        for it in c:
            if isinstance(it, dict):
                if "text" in it and isinstance(it["text"], str):
                    out.append(it["text"])
            elif isinstance(it, str):
                out.append(it)
        return "\n".join(out)
    return str(c)


def strip_think(t):
    if "</think>" in t:
        t = t.split("</think>")[-1]
    return t.strip()


def normalize(messages):
    msgs = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "user")
        if role not in ("system", "user", "assistant", "tool"):
            role = "user"
        msgs.append({"role": role, "content": content_text(m.get("content"))})
    # system only allowed first
    out = []
    for i, m in enumerate(msgs):
        if m["role"] == "system" and i > 0:
            m = {"role": "user", "content": m["content"]}
        out.append(m)
    return out


def render_prefix(tok, ctx):
    try:
        return tok.apply_chat_template(ctx, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        s = ""
        for m in ctx:
            s += f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n"
        return s + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def encode(tok, messages):
    msgs = normalize(messages)
    if msgs and msgs[-1]["role"] == "assistant":
        ctx, resp = msgs[:-1], strip_think(msgs[-1]["content"])
    else:
        ctx, resp = msgs, ""
    if not any(m["role"] == "user" for m in ctx):
        ctx = ctx + [{"role": "user", "content": ""}]
    resp_ids = tok(resp + "<|im_end|>", add_special_tokens=False)["input_ids"]
    while True:
        p_ids = tok(render_prefix(tok, ctx), add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(resp_ids) <= MAX_LEN:
            break
        start = 1 if ctx and ctx[0]["role"] == "system" else 0
        if len(ctx) - start <= 1:
            break
        ctx = ctx[:start] + ctx[start + 2:] if len(ctx) - start > 2 else ctx[:start] + ctx[-1:]
    ids = p_ids + resp_ids
    if len(ids) > MAX_LEN:
        keep = min(len(resp_ids), MAX_LEN // 2)
        ids = p_ids[: MAX_LEN - keep] + resp_ids[-keep:]
    return ids


def build_model(device):
    import torch, torch.nn as nn
    from safetensors import safe_open
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    cfgd = json.load(open(os.path.join(HERE, "config.json")))
    cfgd = dict(cfgd.get("text_config", cfgd))
    cfgd.pop("architectures", None)
    cfg = Qwen3_5TextConfig(**cfgd)
    try:
        import flash_attn  # noqa: F401
        cfg._attn_implementation = "flash_attention_2"
    except Exception:
        cfg._attn_implementation = "sdpa"
    cfg.use_cache = False

    class RewardModel(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.model = Qwen3_5TextModel(cfg)
            self.score = nn.Linear(cfg.hidden_size, 1, bias=True)

        def forward(self, input_ids, attention_mask, last_idx):
            h = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            hl = h[torch.arange(h.shape[0], device=h.device), last_idx]
            return self.score(hl.float()).squeeze(-1)

    torch.cuda.set_device(device)
    torch.set_default_dtype(torch.bfloat16)
    with torch.device(f"cuda:{device}"):
        m = RewardModel(cfg)
    torch.set_default_dtype(torch.float32)
    m.score.float()
    params = dict(m.named_parameters())
    wm = json.load(open(os.path.join(HERE, "model.safetensors.index.json")))["weight_map"]
    by_file = {}
    for k, f in wm.items():
        by_file.setdefault(f, []).append(k)
    seen = set()
    for f, keys in by_file.items():
        with safe_open(os.path.join(HERE, f), "pt", device=f"cuda:{device}") as h:
            for k in keys:
                if k in params:
                    with torch.no_grad():
                        params[k].data.copy_(h.get_tensor(k).to(params[k].dtype))
                    seen.add(k)
    miss = [k for k in params if k not in seen]
    if miss:
        raise RuntimeError(f"reward model weights missing: {miss[:5]}")
    m.eval()
    return m


def worker(rank, device, items, ret):
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HERE)
    items = [(k, encode(tok, msgs)) for k, msgs in items]  # (id, messages) -> (id, token ids)
    m = build_model(device)
    items = sorted(items, key=lambda x: len(x[1]))
    out = {}
    i = 0
    with torch.no_grad():
        while i < len(items):
            L = len(items[i][1])
            j = i
            # grow the batch while padded size stays inside the budget (items sorted by length)
            while j < len(items) and (j - i + 1) * max(L, len(items[j][1])) <= TOKEN_BUDGET:
                L = max(L, len(items[j][1])); j += 1
            j = max(j, i + 1)
            batch = items[i:j]
            Lp = ((max(len(b[1]) for b in batch) + 127) // 128) * 128
            ids = torch.full((len(batch), Lp), PAD_ID, dtype=torch.long)
            mask = torch.zeros((len(batch), Lp), dtype=torch.long)
            for r, (_, s) in enumerate(batch):
                ids[r, : len(s)] = torch.tensor(s, dtype=torch.long); mask[r, : len(s)] = 1
            last = torch.tensor([len(s) - 1 for _, s in batch])
            dv = f"cuda:{device}"
            sc = m(ids.to(dv), mask.to(dv), last.to(dv)).cpu().tolist()
            for (k, _), v in zip(batch, sc):
                out[k] = float(v)
            i = j
    ret.put((rank, out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", type=int, default=0, help="max GPUs to use (0 = all visible)")
    a = ap.parse_args()
    rows = []
    with open(a.inp) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    t0 = time.time()
    import torch
    import torch.multiprocessing as mp
    ngpu = torch.cuda.device_count()
    if a.gpus:
        ngpu = min(ngpu, a.gpus)
    def approx_len(msgs):
        return sum(len(content_text(m.get("content")) if isinstance(m, dict) else 0) for m in (msgs or [])) // 3 + 16
    items = [(n, r.get("messages") or []) for n, r in enumerate(rows)]
    total = sum(approx_len(x[1]) for x in items)
    nw = max(1, min(ngpu, math.ceil(total / 100000), len(items)))
    scores = {}
    if nw == 1:
        import queue
        q = queue.Queue()
        worker(0, 0, items, q)
        scores.update(q.get()[1])
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        order = sorted(items, key=lambda x: -approx_len(x[1]))
        shards, loads = [[] for _ in range(nw)], [0] * nw
        for e in order:
            w = loads.index(min(loads)); shards[w].append(e); loads[w] += approx_len(e[1])
        procs = [ctx.Process(target=worker, args=(w, w, shards[w], q)) for w in range(nw)]
        for p in procs:
            p.start()
        got = 0
        while got < nw:
            try:
                _, part = q.get(timeout=60)
            except Exception:
                if any(p.exitcode not in (None, 0) for p in procs):
                    raise SystemExit("a scoring worker failed")
                continue
            scores.update(part); got += 1
        for p in procs:
            p.join()
    total_tok = total
    with open(a.out, "w") as f:
        for n, r in enumerate(rows):
            f.write(json.dumps({"id": r.get("id", n), "score": scores[n]}) + "\n")
    print(f"scored {len(rows)} conversations (~{total_tok} tokens) on {nw} GPU(s) in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
