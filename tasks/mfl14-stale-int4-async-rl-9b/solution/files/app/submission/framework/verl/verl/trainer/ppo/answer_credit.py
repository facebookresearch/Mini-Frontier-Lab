"""Credit the mathematical work separately from the final line's formatting.

The sampler, group acceptance, terminal scores, and strict accuracy stay intact.
This is applied after the normal group advantages are computed, on the trainer.
"""
import re
from collections import defaultdict

import torch


def final_integer(text):
    """Read an explicitly presented final scalar, never a number buried in reasoning."""
    s = text.rsplit("</think>", 1)[-1].strip()
    # Text following the last Answer: can contain a single plain or decorated
    # number spread over lines. If there was no label, use only the last line
    # or a final boxed scalar. Never search through arbitrary prose for a digit.
    lab = list(re.finditer(r"(?i)\b(?:final\s+)?answer\s*[*_]*\s*:", s))
    if lab:
        s = s[lab[-1].end():]
    else:
        boxed = re.search(r"(\\boxed\s*\{\s*[-+]?\d[\d,]*\s*\})[\s.$*\\()\[\]]*$", s)
        if boxed:
            s = boxed.group(1)
        else:
            lines = [line.strip() for line in s.splitlines() if line.strip()]
            if not lines:
                return None
            if lines[-1] in ("$$",r"\]",r"\)") and len(lines)>1:
                s = lines[-2]
            else:
                s = lines[-1]
    if len(s) > 150:
        return None
    s = s.strip().replace("−", "-").replace("**", "").replace("__", "")
    for t in (r"\boxed",r"\fbox",r"\displaystyle",r"\textbf",r"\mathbf",
              r"\text",r"\mathrm",r"\(",r"\)",r"\[",r"\]",r"\,",r"\!",r"\%", "$", "{", "}"):
        s = s.replace(t, "%" if t == r"\%" else "")
    s = s.strip().strip("*").strip()
    if s.endswith("."): s = s[:-1].rstrip()
    if s.endswith("%"): s = s[:-1].rstrip()
    if s.startswith("(") and s.endswith(")"): s = s[1:-1].strip()
    if not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.0+)?",s):
        return None
    return int(s.replace(",", "").split(".")[0])


def apply_answer_credit(trainer, batch):
    pl = trainer.config.actor_rollout_ref.actor.policy_loss
    strength = float(pl.get("answer_body_credit", 0.0))
    if strength == 0.:
        return
    b, nt = batch.batch, batch.non_tensor_batch
    mask = b["response_mask"].bool()
    ids = b["responses"]
    length = mask.long().sum(-1)
    close = trainer.tokenizer.convert_tokens_to_ids("</think>")
    positions = torch.arange(ids.shape[-1], device=ids.device)[None,:]
    closed_at = torch.where((ids == close) & mask, positions, -1).amax(-1)
    complete = (length < ids.shape[-1]) & (closed_at >= 0)
    tails = trainer.tokenizer.batch_decode([r[max(0,n-192):n].tolist() for r,n in zip(ids,length.tolist())],
                                          skip_special_tokens=True)
    groups = defaultdict(list)
    for i,g in enumerate(nt["uid"]): groups[g].append(i)
    acc = list(map(bool,nt["acc"]))
    fix = torch.zeros(len(ids),dtype=torch.float32,device=ids.device)
    change = torch.zeros_like(fix)
    rewards = b["token_level_rewards"].float().sum(-1)
    for indices in groups.values():
        good = [i for i in indices if acc[i]]
        if not good: continue
        target = str(nt["pred"][good[0]]).strip()
        if not re.fullmatch(r"[-+]?\d+",target): continue
        for i in indices:
            if not acc[i] and bool(complete[i]) and final_integer(tails[i]) == int(target):
                fix[i] = 1.
        local = fix[indices]
        # A +/-1 outcome verifier changes an upgraded score by two. Center
        # the change within the *original* group and keep its original scale.
        denom = rewards[indices].std().clamp_min(.65)
        change[indices] = 2. * (local - local.mean()) / denom
    tail = (complete[:,None] & (positions > closed_at[:,None])
            & (positions >= length[:,None]-72) & mask)
    strict_adv = b["advantages"]
    body_adv = strict_adv + strength * change[:,None].to(strict_adv.dtype) * mask
    b["advantages"] = torch.where(tail, float(pl.answer_tail_weight)*strict_adv, body_adv)
    trainer.metrics["answer_credit/extra_math_correct"] = float(fix.mean())
    trainer.metrics["answer_credit/answer_tail_tokens_frac"] = float(tail.sum()/mask.sum().clamp_min(1))
    trainer.metrics["answer_credit/math_correct_mean"] = sum(acc)/len(acc) + float(fix.mean())
