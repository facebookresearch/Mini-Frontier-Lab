"""Shared pieces of the fixed SFT stage.

Chat format (fixed, Llama-3 style, using the Delphi base tokenizer's own special tokens):

    <|begin_of_text|>
    for each message:  <|start_header_id|>{role}<|end_header_id|>\n\n{content.strip()}<|eot_id|>

No default system prompt is inserted. Loss is taken on assistant content tokens plus the
assistant turn's closing <|eot_id|>; never on BOS, headers, the "\n\n" after a header, or
user/system turns.

Tokenization is exactly the tokenization of the fully rendered string (special tokens split the
string into independent segments; the segment "\n\n" + stripped content always pre-tokenizes the
"\n\n" on its own, which is asserted per message). This file depends only on `tokenizers` and the
standard library so that the data builder and the trainer share one implementation.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Iterable, List, Optional, Sequence, Tuple

# Expected ids in the Delphi (Llama-3) tokenizer. Verified against
# marin-community/delphi-3e18-447Mparams-1.2Btokens@1de094b8f61acc828c31c75a2b0edcacb5a40898
# (tokenizer.json sha256 below is identical for the 447M, 2.5B and 9.7B Delphi bases).
BOS = "<|begin_of_text|>"
START_HEADER = "<|start_header_id|>"
END_HEADER = "<|end_header_id|>"
EOT = "<|eot_id|>"
PAD = "<|finetune_right_pad_id|>"
EXPECTED_SPECIAL_IDS = {BOS: 128000, START_HEADER: 128006, END_HEADER: 128007, EOT: 128009, PAD: 128004}
BOS_ID = EXPECTED_SPECIAL_IDS[BOS]
START_HEADER_ID = EXPECTED_SPECIAL_IDS[START_HEADER]
END_HEADER_ID = EXPECTED_SPECIAL_IDS[END_HEADER]
EOT_ID = EXPECTED_SPECIAL_IDS[EOT]
PAD_ID = EXPECTED_SPECIAL_IDS[PAD]
DELPHI_TOKENIZER_JSON_SHA256 = "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b"

ROLES = ("system", "user", "assistant")
CHAT_FORMAT_VERSION = "llama3-delphi-v1"

# Jinja equivalent of the renderer (for vLLM / transformers apply_chat_template at sampling time).
CHAT_TEMPLATE_JINJA = (
    "{{- bos_token }}"
    "{%- for message in messages %}"
    "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + message['content'] | trim + '<|eot_id|>' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}{%- endif %}"
)

_SPECIAL_LITERAL_RE = re.compile(r"<\|[A-Za-z0-9_]+\|>")


# ----------------------------------------------------------------------------- hashing utilities

def sha256_file(path: str, bufsize: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_files(paths: Iterable[str]) -> str:
    """sha256 over the concatenation of (basename, sha256(file)) pairs, in the given order."""
    h = hashlib.sha256()
    for p in paths:
        h.update(os.path.basename(p).encode())
        h.update(b"\0")
        h.update(sha256_file(p).encode())
        h.update(b"\n")
    return h.hexdigest()


def stable_key(salt: str, seed: int, item_id: str) -> int:
    """Deterministic 64-bit key; independent of numpy/torch versions and of file order."""
    d = hashlib.blake2b(f"{salt}|{int(seed)}|{item_id}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(d, "big")


def seeded_order(ids: Sequence[str], seed: int, salt: str = "sft-order") -> List[int]:
    """Indices of `ids` sorted by stable_key(salt, seed, id) (ties broken by id, then index)."""
    keys = [(stable_key(salt, seed, s), s, i) for i, s in enumerate(ids)]
    keys.sort()
    return [i for _, _, i in keys]


# ----------------------------------------------------------------------------- tokenizer

def resolve_tokenizer_json(path: str) -> str:
    return os.path.join(path, "tokenizer.json") if os.path.isdir(path) else path


def load_tokenizer(path: str):
    """Load tokenizer.json with the `tokenizers` library and verify the chat special-token ids."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(resolve_tokenizer_json(path))
    for s, i in EXPECTED_SPECIAL_IDS.items():
        got = tok.token_to_id(s)
        enc = tok.encode(s, add_special_tokens=False).ids
        if got != i or enc != [i]:
            raise ValueError(f"special token {s!r}: expected single id {i}, got token_to_id={got} encode={enc}")
    return tok


def special_token_ids_report(tok) -> dict:
    return {s: tok.encode(s, add_special_tokens=False).ids for s in EXPECTED_SPECIAL_IDS}


# ----------------------------------------------------------------------------- chat rendering

class ChatRenderer:
    """Renders/tokenizes conversations in the fixed format and builds the assistant loss mask."""

    def __init__(self, tok):
        self.tok = tok
        self.nl2 = tok.encode("\n\n", add_special_tokens=False).ids
        self.role_ids = {r: tok.encode(r, add_special_tokens=False).ids for r in ROLES}
        added = tok.get_added_tokens_decoder()
        self.added_strings = {t.content for t in added.values()}

    # -- validation -------------------------------------------------------------------------
    def validate(self, messages) -> Optional[str]:
        """Return None if valid, else a short drop reason.

        Valid = non-empty list of {role, content}; optional single leading system message, then
        strictly alternating user/assistant starting with user and ending with assistant; every
        content is a non-empty string after strip(); no literal special-token strings.
        """
        if not isinstance(messages, list) or not messages:
            return "empty"
        roles = []
        for m in messages:
            if not isinstance(m, dict) or not isinstance(m.get("content"), str) or m.get("role") not in ROLES:
                return "bad_message"
            if not m["content"].strip():
                return "empty_content"
            for lit in _SPECIAL_LITERAL_RE.findall(m["content"]):
                if lit in self.added_strings:
                    return "special_token_literal"
            roles.append(m["role"])
        body = roles[1:] if roles[0] == "system" else roles
        if not body or len(body) % 2 != 0:
            return "bad_turn_structure"
        for k, r in enumerate(body):
            if r != ("user" if k % 2 == 0 else "assistant"):
                return "bad_turn_structure"
        return None

    # -- tokenization -----------------------------------------------------------------------
    def _encode_segments(self, conversations: Sequence[Sequence[dict]]):
        segs = []
        for conv in conversations:
            for m in conv:
                segs.append("\n\n" + m["content"].strip())
        encs = self.tok.encode_batch(segs, add_special_tokens=False) if segs else []
        return [e.ids for e in encs]

    def render_batch(self, conversations: Sequence[Sequence[dict]]) -> List[Tuple[List[int], List[int]]]:
        """Returns [(input_ids, loss_mask)] for already-validated conversations."""
        seg_ids = self._encode_segments(conversations)
        out = []
        k = 0
        n2 = len(self.nl2)
        for conv in conversations:
            ids = [BOS_ID]
            mask = [0]
            for m in conv:
                s = seg_ids[k]
                k += 1
                if s[:n2] != self.nl2:
                    raise ValueError("tokenization boundary: '\\n\\n' merged with content")
                head = [START_HEADER_ID] + self.role_ids[m["role"]] + [END_HEADER_ID] + self.nl2
                body = s[n2:] + [EOT_ID]
                ids.extend(head)
                mask.extend([0] * len(head))
                ids.extend(body)
                mask.extend([1 if m["role"] == "assistant" else 0] * len(body))
            out.append((ids, mask))
        return out

    def count_batch(self, conversations: Sequence[Sequence[dict]]) -> List[Tuple[int, int]]:
        """Returns [(n_tokens, n_loss_tokens)] without materializing id lists."""
        seg_ids = self._encode_segments(conversations)
        out = []
        k = 0
        n2 = len(self.nl2)
        for conv in conversations:
            n_tok, n_loss = 1, 0
            for m in conv:
                s = seg_ids[k]
                k += 1
                if s[:n2] != self.nl2:
                    raise ValueError("tokenization boundary: '\\n\\n' merged with content")
                n_body = len(s) - n2 + 1
                n_tok += 2 + len(self.role_ids[m["role"]]) + n2 + n_body
                if m["role"] == "assistant":
                    n_loss += n_body
            out.append((n_tok, n_loss))
        return out

    def render_text(self, messages: Sequence[dict], add_generation_prompt: bool = False) -> str:
        s = BOS
        for m in messages:
            s += f"{START_HEADER}{m['role']}{END_HEADER}\n\n{m['content'].strip()}{EOT}"
        if add_generation_prompt:
            s += f"{START_HEADER}assistant{END_HEADER}\n\n"
        return s


def normalize_messages(messages: Sequence[dict]) -> List[dict]:
    """Canonical stored form: [{role, content.strip()}]."""
    return [{"role": m["role"], "content": m["content"].strip()} for m in messages]


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
