"""Shared helpers for Muse data generation (rendering exactly as the public dev twins do)."""
import json, os
MUSE = "/model-cache/muse"
BOS, EOT, EOM, START, MESSAGE, END_OF_TEXT = 200000, 200008, 200007, 200022, 200023, 200001
CURRENT_DATE = "2026-10-15"
MAX_SEQ = 4096

_tok = None
def tok():
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(MUSE)
    return _tok

def render(messages, strength, tools=None, ns_desc=None, add_generation_prompt=True, current_date=CURRENT_DATE):
    kw = dict(tokenize=False, add_generation_prompt=add_generation_prompt, reasoning_strength=strength,
              current_date=current_date)
    if tools:
        kw["tools"] = tools
        if ns_desc is not None:
            kw["tool_namespace_descriptions"] = ns_desc
    text = tok().apply_chat_template(messages, **kw)
    ids = tok()(text, add_special_tokens=False)["input_ids"]
    return ids
