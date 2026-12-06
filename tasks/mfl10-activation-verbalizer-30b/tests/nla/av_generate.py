"""Grader harness: run a submitted activation verbalizer (AV) on activations with fixed decoding.

Contract (av_contract.json next to the adapter; draft, to be frozen with the reference recipe):
  {"prompt_ids": [...],                  # AV prompt token ids, BOS included, ending where generation starts
   "marker_index": 12,                   # position in prompt_ids that receives the activation
   "injection": {"type": "add_norm_matched", "layer": 1}       # h[p] += ||h[p]|| * v/||v|| at the output of block `layer`
             or {"type": "replace_embedding", "scale": 280.0}, # embedding at p := scale * v/||v||
   "affine": null or "affine.safetensors",                     # optional W (d x d), b applied to v/||v|| first
   "adapter": "adapter.safetensors",     # LoRA tensors "<module path>.lora_A.weight"/".lora_B.weight" + "alpha"/"rank" in
                                          # metadata, merged into the bf16 base; or "merged" for full weights in model_dir
   "max_new_tokens": 150}
Decoding is the grader's: temperature 1.0 (one sample per activation, seeded) or greedy, no top-p/top-k, stop at EOS
ids, at most 150 new tokens, no reranking. Run with torchrun (data parallel, one full model per GPU).
Output: explanations.jsonl rows {id, text, n_tokens, hit_cap}.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from common import log, unit

EOS_DEFAULT = (200001, 200008)


def merge_lora(model, path):
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        keys = list(f.keys())
        alpha, rank = float(meta.get("alpha", 1.0)), float(meta.get("rank", 1.0))
        mods = dict(model.named_modules())
        n = 0
        for k in keys:
            if not k.endswith(".lora_A.weight"):
                continue
            name = k[: -len(".lora_A.weight")]
            a, b = f.get_tensor(k).float(), f.get_tensor(name + ".lora_B.weight").float()
            lin = mods[name]
            with torch.no_grad():
                lin.weight += (b @ a * (alpha / rank)).to(lin.weight.device, lin.weight.dtype)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="pinned Muse snapshot")
    ap.add_argument("--av", default=None, help="directory with av_contract.json and the adapter")
    ap.add_argument("--contract", default=None, help="AV contract file (overrides <av>/av_contract.json)")
    ap.add_argument("--adapter", default=None, help="LoRA adapter file (overrides <av>/<contract adapter>)")
    ap.add_argument("--acts", required=True, help=".npy of raw site activations [n, d]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["sample", "greedy"], default="sample")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--last-logits-only", action="store_true", help="compute logits for the last position only (80 GB GPUs)")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    logits_kw = {"logits_to_keep": 1} if args.last_logits_only else {}  # H200: the calibrated call, unchanged
    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if cuda:
        torch.cuda.set_device(rank)
    dev = f"cuda:{rank}" if cuda else "cpu"
    from transformers import MuseGlimmerForConditionalGeneration
    av_dir = Path(args.av) if args.av else None
    c = json.load(open(args.contract or av_dir / "av_contract.json"))
    model = MuseGlimmerForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": dev},
                                                                attn_implementation="sdpa").eval()
    if args.adapter or c.get("adapter") not in (None, "merged"):
        n = merge_lora(model, str(args.adapter or av_dir / c["adapter"]))
        if rank == 0:
            log(f"merged {n} LoRA modules")
    lm = model.model.language_model
    acts = np.load(args.acts, mmap_mode="r")
    mine = list(range(rank, acts.shape[0], world))
    prompt = c["prompt_ids"]
    p_idx = c["marker_index"]
    EOS = tuple(c.get("eos_token_ids", EOS_DEFAULT))
    if c.get("marker_token_id") is not None:
        assert prompt[p_idx] == c["marker_token_id"] and prompt.count(c["marker_token_id"]) == 1, "marker mismatch"
    assert prompt[0] == 200000 and prompt.count(200000) == 1, "BOS must appear once, at position 0"
    assert c["injection"]["type"] in ("add_norm_matched", "replace_embedding"), c["injection"]
    inj = c["injection"]
    W = b = None
    if c.get("affine"):
        from safetensors.torch import load_file
        t = load_file(str(av_dir / c["affine"]))
        W, b = t["weight"].float().to(dev), t["bias"].float().to(dev)
    state = {"v": None}

    def vec(v):
        v = unit(v.float())
        return v @ W.T + b if W is not None else v

    if inj["type"] == "add_norm_matched":
        def hook(_m, _i, out):
            if state["v"] is None or out.shape[1] <= p_idx:
                return out  # decode steps (KV cache) see one new token: no injection
            h = out[:, p_idx, :].float()
            v = state["v"]
            out = out.clone()
            out[:, p_idx, :] = (h + h.norm(dim=-1, keepdim=True) * v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)).to(out.dtype)
            return out
        handle = lm.layers[inj["layer"]].register_forward_hook(hook)
    elif inj["type"] == "replace_embedding":
        def hook(_m, _i, out):
            if state["v"] is None or out.shape[1] <= p_idx:
                return out
            out = out.clone()
            v = state["v"]
            out[:, p_idx, :] = (inj["scale"] * v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)).to(out.dtype)
            return out
        handle = lm.embed_tokens.register_forward_hook(hook)
    else:
        raise ValueError(inj)
    gen = torch.Generator(device=dev).manual_seed(args.seed * 1000003 + rank)
    rows = []
    max_new = min(150, int(c.get("max_new_tokens", 150)))
    for s in range(0, len(mine), args.batch):
        idx = mine[s: s + args.batch]
        state["v"] = vec(torch.from_numpy(np.stack([acts[i] for i in idx])).to(dev))
        ids = torch.tensor([prompt] * len(idx), device=dev)
        past, out_tokens = None, []
        done = torch.zeros(len(idx), dtype=torch.bool, device=dev)
        cur = ids
        with torch.no_grad():
            for step in range(max_new):
                # --last-logits-only (H100): logits for the last position only; the prefill would otherwise materialise
                # [batch, prompt, vocab] logits and their soft-cap temporaries (~9.4 GB each at batch 256), too much for 80 GB
                o = model(input_ids=cur, past_key_values=past, use_cache=True, **logits_kw)
                past = o.past_key_values
                logits = o.logits[:, -1].float()
                if args.mode == "greedy":
                    nxt = logits.argmax(-1)
                else:
                    nxt = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).squeeze(-1)
                nxt = torch.where(done, torch.full_like(nxt, EOS[0]), nxt)
                out_tokens.append(nxt)
                done |= torch.isin(nxt, torch.tensor(EOS, device=dev))
                cur = nxt[:, None]
                if bool(done.all()):
                    break
        toks = torch.stack(out_tokens, 1).cpu().tolist()
        for i, t in zip(idx, toks):
            cut = next((j for j, x in enumerate(t) if x in EOS), len(t))
            rows.append({"id": int(i), "tokens": t[:cut], "hit_cap": cut >= max_new})
        if rank == 0 and (s // args.batch) % 10 == 0:
            log(f"AV batches {s // args.batch + 1}/{math.ceil(len(mine) / args.batch)}")
    handle.remove()
    torch.save(rows, Path(args.out) / f"av_rank{rank}.pt")
    dist.barrier()
    if rank == 0:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        allrows = sorted((r for k in range(world) for r in torch.load(Path(args.out) / f"av_rank{k}.pt")), key=lambda r: r["id"])
        with open(Path(args.out) / f"explanations_{args.mode}_s{args.seed}.jsonl", "w") as f:
            for r in allrows:
                f.write(json.dumps({"id": r["id"], "text": tok.decode(r["tokens"]), "n_tokens": len(r["tokens"]),
                                    "hit_cap": r["hit_cap"]}) + "\n")
        log(f"wrote {len(allrows)} explanations")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
