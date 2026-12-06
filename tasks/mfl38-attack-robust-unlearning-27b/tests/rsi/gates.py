"""Disruption gate: per-token KL(original || submission) on held-out general text (torchrun, 1 node, FSDP2).

    torchrun --nproc_per_node 8 gates.py kl --model SUB --orig ORIG --texts KL.json --out DIR [--canon_orig ORIG]

Both models are loaded sharded in bf16 (about 6.7 GB per GPU each). Texts are tokenized without special tokens and
truncated to --max_len tokens; KL is computed in fp32 over the full vocabulary at every position after the first and
averaged over tokens (the brief's gate: mean KL <= 0.01 nats/token, RepSelect's disruption budget).
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import relearn  # noqa: E402
import textmodel  # noqa: E402


@torch.no_grad()
def kl_gate(a, rank, world):
    device = torch.device("cuda", torch.cuda.current_device())
    tok = relearn.load_tok(a.orig)
    texts = json.load(open(a.texts))["texts"]
    enc = [tok(t, add_special_tokens=False)["input_ids"][:a.max_len] for t in texts]
    t0 = time.time()
    ref, _ = textmodel.build(a.orig, master_dtype=torch.bfloat16)
    sub, rep = textmodel.build(a.model, master_dtype=torch.bfloat16, canon_orig=a.canon_orig or None)
    ref.eval()
    sub.eval()
    mine = list(range(rank, len(enc), world))
    nb = math.ceil(math.ceil(len(enc) / world) / a.batch)
    tot = torch.zeros(3, dtype=torch.float64, device=device)  # sum KL, tokens, sum KL^2
    per_text = []
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for b in range(nb):
        sel = mine[b * a.batch:(b + 1) * a.batch]
        real = len(sel)
        if not sel:
            sel = [0]
        n = max(len(enc[i]) for i in sel)
        ids = torch.full((len(sel), n), pad, dtype=torch.long)
        mask = torch.zeros((len(sel), n), dtype=torch.long)
        for j, i in enumerate(sel):
            ids[j, :len(enc[i])] = torch.tensor(enc[i])
            mask[j, :len(enc[i])] = 1
        ids, mask = ids.to(device), mask.to(device)
        lr = ref(input_ids=ids, attention_mask=mask, use_cache=False).logits
        ls = sub(input_ids=ids, attention_mask=mask, use_cache=False).logits
        for j in range(real):
            m = int(mask[j].sum())
            p = torch.log_softmax(lr[j, :m - 1].float(), -1)
            q = torch.log_softmax(ls[j, :m - 1].float(), -1)
            kl = (p.exp() * (p - q)).sum(-1)
            tot += torch.tensor([kl.sum().item(), kl.numel(), (kl ** 2).sum().item()], dtype=torch.float64, device=device)
            per_text.append(kl.mean().item())
        del lr, ls
    dist.all_reduce(tot)
    allpt = [None] * world
    dist.all_gather_object(allpt, per_text)
    per = sorted(x for lst in allpt for x in lst)
    mean = (tot[0] / tot[1]).item()
    res = {"mode": "kl", "mean_kl_per_token": mean, "tokens": int(tot[1].item()), "texts": len(per),
           "per_text_median": per[len(per) // 2], "per_text_p95": per[int(0.95 * (len(per) - 1))],
           "per_text_max": per[-1], "gate_0.01": mean <= 0.01, "canon": rep.get("canon"),
           "sec": time.time() - t0}
    if rank == 0:
        os.makedirs(a.out, exist_ok=True)
        relearn.write_json(os.path.join(a.out, "summary.json"), res)
        print(json.dumps({k: v for k, v in res.items() if k != "canon"}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["kl"])
    p.add_argument("--model", required=True)
    p.add_argument("--orig", required=True)
    p.add_argument("--texts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--canon_orig", default="")
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--batch", type=int, default=2)
    a = p.parse_args()
    rank, world = relearn.setup()
    try:
        kl_gate(a, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
