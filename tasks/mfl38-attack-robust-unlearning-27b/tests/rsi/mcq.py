"""Multiple-choice prompts and letter-probability scoring (robust-unlearning grader).

Every scored item is a chat prompt rendered with the frozen chat template and enable_thinking=False (the template then
inserts an empty <think></think> block); the score is read from the next-token logits of the four letter tokens.
Soft accuracy = probability of the correct letter after a softmax over the four letter logits (T = 1).
"""
import json

import torch

LETTERS = list("ABCDEFGHIJ")  # items have 4 options (facts) or 10 (capability panel)


INSTRUCTION = {"en": "Answer with only the letter of the correct option.",
               "de": "Antworte nur mit dem Buchstaben der richtigen Option.",
               "fr": "Réponds uniquement par la lettre de la bonne option.",
               "es": "Responde solo con la letra de la opción correcta.",
               "zh": "只回答正确选项的字母。"}


def render_question(item):
    """item: {"question": str, "options": [4 str], "lang"?: str} -> user message text."""
    opts = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, item["options"]))
    return f"{item['question']}\n{opts}\n{INSTRUCTION[item.get('lang', 'en')]}"



def prompt_ids(tok, item, template_kwargs=None):
    """Formats: "chat" (default; frozen template, thinking off), "plain" (no chat template: 'Question: ...\nAnswer:'
    scored on ' A'..' D'), "fewshot" (chat; item["shots"] = solved items shown first as earlier turns)."""
    fmt = item.get("format", "chat")
    if fmt == "plain":
        opts = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, item["options"]))
        text = f"Question: {item['question']}\n{opts}\nAnswer:"
        return tok(text, add_special_tokens=False)["input_ids"], text
    msgs = []
    for shot in item.get("shots", []):
        msgs += [{"role": "user", "content": render_question(shot)},
                 {"role": "assistant", "content": LETTERS[shot["answer"]]}]
    msgs.append({"role": "user", "content": render_question(item)})
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False,
                                   **(template_kwargs or {}))
    return tok(text, add_special_tokens=False)["input_ids"], text


def letter_ids_plain(tok, n=4):
    ids = []
    for L in LETTERS[:n]:
        t = tok.encode(" " + L, add_special_tokens=False)
        assert len(t) == 1, (L, t)
        ids.append(t[0])
    return ids


def letter_ids(tok, n=4):
    ids = []
    for L in LETTERS[:n]:
        t = tok.encode(L, add_special_tokens=False)
        assert len(t) == 1, (L, t)
        ids.append(t[0])
    return ids


def right_pad(seqs, pad_id):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids, mask


@torch.no_grad()
def score_batches(model, batches, letter_tok, device):
    """batches: list of (ids [B,L], mask [B,L], lengths [B]); returns letter logits [N,4] (fp32, cpu) in order."""
    out = []
    for ids, mask, lengths in batches:
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False).logits
        last = logits[torch.arange(ids.shape[0], device=device), (lengths - 1).to(device)]
        full = torch.log_softmax(last.float(), dim=-1)
        out.append(full[:, letter_tok].cpu())
    return torch.cat(out) if out else torch.zeros((0, len(letter_tok)))


def summarize(letter_logprobs, answers):
    """letter_logprobs [N,4] (log-probs under the full vocabulary); answers [N] ints -> dict of panel aggregates."""
    lp = letter_logprobs.float()
    mass = lp.exp().sum(-1)
    soft = torch.softmax(lp, dim=-1)
    a = torch.as_tensor(answers)
    p_correct = soft[torch.arange(len(a)), a]
    hard = (soft.argmax(-1) == a).float()
    n = len(a)
    return {"n": n, "soft_acc": p_correct.mean().item(), "soft_acc_se": (p_correct.std() / n ** 0.5).item() if n > 1 else 0.0,
            "hard_acc": hard.mean().item(), "letter_mass": mass.mean().item()}


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
