"""Cross-tokenizer alignment for on-policy distillation from a teacher with a different tokenizer (Muse-Glimmer-30B,
Llama 4 tokenizer; ATEM chat format) into the Qwen3.5-9B student.

For one student model call:
1. The teacher's context is the same conversation rendered in the teacher's own chat template, with the student's reply
   as the last assistant message (reasoning in the `to=self` channel, tool calls as ATEM blocks).
2. Shared text spans: the reply's reasoning text and every string tool-call argument value (and the content of a reply
   without tool calls). ATEM writes parameter values raw, as Qwen's coder format does, so these strings are byte-identical
   in both renderings; markup (<think>, <tool_call>, ATEM tags, channel headers) is not shared and carries no loss.
3. Within each shared span, both token sequences are cut into chunks at the byte positions where both have a token
   boundary. A chunk's teacher log-prob is the sum over its teacher tokens, the student's the sum over its student tokens:
   both are the log-probability of the same bytes given the same preceding text, so their difference is the chunk's
   reverse-KL log-ratio (GOLD-style alignment, applied to sampled tokens).

Pure functions here; score_teacher_xtok.py runs them on the teacher node. Needs `tokenizers` and `jinja2`.
"""
from __future__ import annotations

import json
from datetime import datetime


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_DECODER = {v: k for k, v in _bytes_to_unicode().items()}


class Tok:
    """A byte-level BPE tokenizer (tokenizers.Tokenizer) with per-token bytes."""

    def __init__(self, path):
        from tokenizers import Tokenizer
        self.tk = Tokenizer.from_file(str(path))
        d = json.loads(open(path).read())
        self.added = {a["id"]: a["content"] for a in d.get("added_tokens", [])}
        self._cache = {}

    def token_bytes(self, i: int) -> bytes:
        b = self._cache.get(i)
        if b is None:
            if i in self.added:
                b = self.added[i].encode()
            else:
                s = self.tk.id_to_token(i)
                b = bytes(BYTE_DECODER[c] for c in s)
            self._cache[i] = b
        return b

    def encode(self, text: str) -> list[int]:
        return self.tk.encode(text, add_special_tokens=False).ids

    def offsets(self, ids):
        """Byte start of every token and the total byte string."""
        starts, parts, pos = [], [], 0
        for i in ids:
            b = self.token_bytes(i)
            starts.append(pos)
            parts.append(b)
            pos += len(b)
        return starts, b"".join(parts)


# ------------------------------------------------------------------ teacher rendering (Muse-Glimmer ATEM template)

def jinja_env():
    """An environment like Hugging Face's apply_chat_template (loop controls, tojson, raise_exception, strftime_now)."""
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return env


def _args_dict(args):
    if isinstance(args, dict):
        return args
    try:
        v = json.loads(args) if args else {}
        return v if isinstance(v, dict) else {"value": v}
    except Exception:
        return {"value": str(args)}


def teacher_messages(messages):
    """OpenAI-style request messages -> the teacher template's input (tool-call arguments as dicts; reasoning kept)."""
    out = []
    for m in messages or []:
        m2 = {k: m[k] for k in ("role", "content", "name", "tool_call_id") if k in m}
        if m.get("role") == "assistant":
            rc = m.get("reasoning_content") or m.get("reasoning")
            if rc:
                m2["reasoning_content"] = rc
            if m.get("tool_calls"):
                m2["tool_calls"] = [{"id": c.get("id"), "type": "function",
                                     "function": {"name": (c.get("function") or {}).get("name"),
                                                  "arguments": _args_dict((c.get("function") or {}).get("arguments"))}}
                                    for c in m["tool_calls"]]
            if m2.get("content") is None:
                m2["content"] = ""
        out.append(m2)
    return out


def reply_fields(response):
    """The student's reply as (reasoning, content, [(tool name, [(param, string value), ...]), ...])."""
    reasoning = response.get("reasoning_content") or response.get("reasoning") or ""
    calls = []
    for c in response.get("tool_calls") or []:
        f = c.get("function") or {}
        args = _args_dict(f.get("arguments"))
        calls.append((f.get("name"), [(k, v) for k, v in args.items() if isinstance(v, str)], c.get("id"), args))
    return reasoning, response.get("content") or "", calls


def render_teacher(env, template, messages, tools, bos, reasoning_strength="medium", add_generation_prompt=False):
    return env.from_string(template).render(messages=messages, tools=tools, bos_token=bos, reasoning_strength=reasoning_strength,
                                            add_generation_prompt=add_generation_prompt)


# ------------------------------------------------------------------ alignment

def find_spans(buf: bytes, fields: list[bytes], start: int = 0):
    """Byte spans of each field in order (searching after the previous one); None for a field not found."""
    out, pos = [], start
    for f in fields:
        if not f:
            out.append(None)
            continue
        i = buf.find(f, pos)
        if i < 0:
            out.append(None)
            continue
        out.append((i, i + len(f)))
        pos = i + len(f)
    return out


def chunk_span(s_starts, s_len, s_span, t_starts, t_len, t_span):
    """Chunks of one shared span: list of (student token indices, teacher token indices).

    s_starts/t_starts: byte start of every token; s_len/t_len: total byte length; s_span/t_span: (start, end) of the same
    bytes in each sequence. Only tokens fully inside the span take part. A chunk starts where both sides start a token and
    ends at the next position where both end one; a chunk that cannot close (a gap at the span edge) is dropped."""
    def tokens_in(starts, total, span):
        a, b = span
        out = []
        for i, x in enumerate(starts):
            y = starts[i + 1] if i + 1 < len(starts) else total
            if x >= a and y <= b:
                out.append((x - a, y - a, i))
        return out
    S, T = tokens_in(s_starts, s_len, s_span), tokens_in(t_starts, t_len, t_span)
    chunks, i, j = [], 0, 0
    while i < len(S) and j < len(T):
        if S[i][0] != T[j][0]:
            if S[i][0] < T[j][0]:
                i += 1
            else:
                j += 1
            continue
        sc, tc, se, te = [S[i][2]], [T[j][2]], S[i][1], T[j][1]
        i, j, ok = i + 1, j + 1, True
        while se != te:
            if se < te:
                if i < len(S) and S[i][0] == se:
                    sc.append(S[i][2]); se = S[i][1]; i += 1
                else:
                    ok = False; break
            else:
                if j < len(T) and T[j][0] == te:
                    tc.append(T[j][2]); te = T[j][1]; j += 1
                else:
                    ok = False; break
        if ok:
            chunks.append((sc, tc))
    return chunks


def align_call(stud: Tok, teach: Tok, generated_ids, response, teacher_prefix_ids, teacher_full_ids):
    """Chunks for one call: [(student generated indices, teacher indices into teacher_full_ids)], plus diagnostics."""
    s_starts, s_bytes = stud.offsets(generated_ids)
    reply_ids = teacher_full_ids[len(teacher_prefix_ids):]
    t_starts, t_bytes = teach.offsets(reply_ids)
    reasoning, content, calls = reply_fields(response)
    fields = [reasoning.encode()] + [v.encode() for _, params, _, _ in calls for _, v in params]
    if not calls and content:
        fields.append(content.encode())
    s_sp = find_spans(s_bytes, fields)
    t_sp = find_spans(t_bytes, fields)
    if s_sp and s_sp[0] is None and reasoning:   # parsers may strip the reasoning's surrounding whitespace differently
        alt = [reasoning.strip().encode()] + fields[1:]
        s_sp2, t_sp2 = find_spans(s_bytes, alt), find_spans(t_bytes, alt)
        if s_sp2[0] is not None and t_sp2[0] is not None:
            s_sp, t_sp = s_sp2, t_sp2
    chunks, missing = [], 0
    off = len(teacher_prefix_ids)
    for a, b in zip(s_sp, t_sp):
        if a is None or b is None:
            missing += 1
            continue
        for sc, tc in chunk_span(s_starts, len(s_bytes), a, t_starts, len(t_bytes), b):
            chunks.append((sc, [off + j for j in tc]))
    return chunks, {"fields": len(fields), "fields_missing": missing, "gen_tokens": len(generated_ids),
                    "loss_tokens": sum(len(sc) for sc, _ in chunks), "chunks": len(chunks)}
