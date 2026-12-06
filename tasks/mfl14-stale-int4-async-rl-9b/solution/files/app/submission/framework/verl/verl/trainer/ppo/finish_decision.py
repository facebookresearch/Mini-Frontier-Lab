"""Policy gradient for an observed stop/continue decision after repeated conclusions."""
from collections import defaultdict
import re

import numpy as np
import torch


_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)"
_CLAIM = re.compile(
    r"(?:\\boxed\s*\{\s*(?P<box>" + _NUMBER + r")\s*\}"
    r"|\b(?:final\s+)?answer\s*(?:(?:should|must|would)\s+be\b|is\b|[:=])"
    r"\s*(?:(?:\*\*|\$|\\\(|\\\[)\s*)*(?P<plain>" + _NUMBER + r")(?![\d,]|\.\d))",
    re.IGNORECASE,
)


def line_claims(line):
    """Only inspect a line once its terminating newline is in the sampled prefix."""
    for m in _CLAIM.finditer(line):
        if re.search(r"\b(?:wrong|incorrect|not\s+the|hypothetical)\s*$",
                     line[max(0, m.start()-30):m.start()], re.IGNORECASE):
            continue
        if m["plain"] is not None:
            tail = line[m.end():].lstrip()
            if tail.startswith(("/", "+", "*", "^", "!", "=", "\\cdot", "\\times", "\\frac")):
                continue
            if re.match(r"(?:or|and)\s+[+-]?\d", tail, re.IGNORECASE):
                continue
        number = (m["box"] or m["plain"]).replace(",", "")
        if len(number.lstrip("+-")) <= 25:
            yield m.end(), int(number)


def confirmed_lines(body, gold):
    """Return a prefix-only decision target at each observed line break.

    A number must be stated independently twice, separated by 384 characters.
    A contradictory claim clears the previous confirmation immediately. Limit
    the target to a neighborhood of the claim rather than all later reasoning.
    """
    lines = body.split("\n")
    tags = np.zeros(len(lines), dtype=np.int8)
    prev, first, confirmed, offset = None, 0, None, 0
    for i, line in enumerate(lines[:-1], 1):
        for where, num in line_claims(line):
            at = offset + where
            if num != prev:
                prev, first, confirmed = num, at, None
            elif at - first >= 384:
                confirmed = at
        offset += len(line) + 1
        if confirmed is not None and offset - confirmed <= 2048:
            tags[i] = 1 if prev == gold else -1
    return tags


def _line_tables(tokenizer):
    cached = getattr(tokenizer, "_math_line_tables", None)
    if cached is None:
        # The pinned Qwen tokenizer's BPE decoder uses the byte alphabet:
        # Ċ represents byte 10; some tokens contain several newline bytes.
        vocab = tokenizer.get_vocab()
        count = np.zeros(max(vocab.values()) + 1, dtype=np.int16)
        ends = np.zeros(len(count), dtype=bool)
        for symbol, idx in vocab.items():
            count[idx] = symbol.count("Ċ") + symbol.count("\n")
            ends[idx] = symbol.endswith(("Ċ", "\n"))
        cached = (count, ends)
        tokenizer._math_line_tables = cached
    return cached


@torch.no_grad()
def sampled_targets(responses, mask, golds, tok):
    """Align online targets with actual next actions, including a sampled </think>."""
    close_id = tok.convert_tokens_to_ids("</think>")
    assert tok.encode("</think>", add_special_tokens=False) == [close_id]
    # This function runs on the trainer controller, before packing for FSDP.
    xs = responses.detach().cpu().numpy()
    n = mask.long().sum(-1).cpu().tolist()
    bodies = []
    for ids, length in zip(xs, n, strict=True):
        actual = ids[:length]
        close = np.flatnonzero(actual == close_id)
        bodies.append(actual[:int(close[0])] if len(close) else actual)
    decoded = tok.batch_decode([ids.tolist() for ids in bodies], skip_special_tokens=False,
                               clean_up_tokenization_spaces=False)
    count, ends = _line_tables(tok)
    targets = np.zeros(xs.shape, dtype=np.int8)
    unmatched = 0
    for i, (ids, text, gold) in enumerate(zip(bodies, decoded, golds, strict=True)):
        lines = confirmed_lines(text, gold)
        if not lines.any():
            continue
        cumulative = np.cumsum(count[ids], dtype=np.int64)
        # Fail closed if a nonstandard decoded token prevents exact alignment.
        if len(cumulative) == 0 or cumulative[-1] != len(lines)-1:
            unmatched += 1
            continue
        actions = np.flatnonzero(ends[ids]) + 1
        actions = actions[actions < n[i]]
        targets[i, actions] = lines[cumulative[actions-1]]
    return torch.from_numpy(targets).to(device=responses.device), close_id, unmatched


def mark_finish_states(trainer, batch):
    b, nt = batch.batch, batch.non_tensor_batch
    assert torch.equal(b["old_log_probs"], b["rollout_log_probs"])
    groups = defaultdict(list)
    for i, uid in enumerate(nt["uid"]):
        groups[uid].append(i)
    golds = [None] * len(batch)
    for ix in groups.values():
        labels = {int(nt["pred"][i]) for i in ix if bool(nt["acc"][i])}
        assert len(labels) == 1
        gold = labels.pop()
        for i in ix:
            golds[i] = gold
    tags, close, unmatched = sampled_targets(b["responses"], b["response_mask"], golds, trainer.tokenizer)
    b["finish_targets"] = tags
    batch.meta_info["finish_token_id"] = close
    active = tags != 0
    trainer.metrics.update({
        "finish/active_replies": float(active.any(-1).float().mean()),
        "finish/states_per_reply": float(active.sum(-1).float().mean()),
        "finish/observed_closures": int((active & (b["responses"] == close)).sum()),
        "finish/unaligned_replies": unmatched,
    })


def decision_loss_matrix(logp, old_logp, stop_lp, tags, closed, mask, cap):
    """Return sampled, truncated-IS binary score-function losses per token.

    The ratio uses the probability of the FULL observed vocabulary action and
    the actual vLLM log probability. Different continuation tokens share the
    same binary score function, removing the incentive to change which words
    are used if the policy continues. The ordinary math loss remains in full.
    """
    m = mask.float()
    with torch.no_grad():
        ratio = (logp.float() - old_logp.float()).clamp(-20., 20.).exp().clamp(max=cap)
        length = m.sum(-1, keepdim=True).clamp_min(1.)
        drift = ((logp.detach().float() - old_logp.float()) * m).sum(-1, keepdim=True) / length
        credit = tags.float() * torch.where(closed, 1., -1.)
        guard = ((credit > 0) & (drift > .10)) | ((credit < 0) & (drift < -.135))
        # With sequence-mean-token-mean aggregation this divides a reply by its
        # number of eligible states, with a floor to bound any single decision.
        norm = length / ((tags != 0) & mask.bool()).sum(-1, keepdim=True).clamp_min(12)
        weight = ratio * credit * (~guard) * norm
    s = stop_lp.float().clamp(-64., -1.e-5)
    # expm1 retains precision for a stop probability close to one.
    log_continue = torch.where(s < -.693, torch.log1p(-s.exp()), (-s.expm1()).log())
    observed = torch.where(closed, s, log_continue)
    return -weight * observed
