"""Rehearsal rows sampled from this run's own checkpoint in the ordinary single pass.

The pool only contains competition mathematics.  One epoch of it left the
second pass clearly worse than the single pass on everything else (measured on
held-out non-maths text), and the single pass itself drifting.  These rows are
samples drawn from the run's own epoch-1 checkpoint: unconditional documents
and self-written user turns with the model's own responses.  Only the
model-generated continuation carries loss, in both training modes.
"""
from __future__ import annotations
from dataclasses import replace
import hashlib
import json


def add_self_rows(view, path: str):
    from data import TokenRow
    raw = b''.join(open(x, 'rb').read() for x in path.split(','))
    extra = []
    for line in raw.decode().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ids = tuple(int(x) for x in r['ids'])
        start = int(r['completion_start'])
        if not (1 <= start < len(ids) <= view.context_length):
            raise ValueError('Invalid self-generated row')
        name = 'self#' + str(r['id'])
        extra.append(TokenRow(name, name, '', ids, start, ''))
    return replace(view, rows=view.rows + tuple(extra)), {'rows': len(extra), 'sha256': hashlib.sha256(raw).hexdigest(),
        'input_tokens': sum(len(r.input_ids) for r in extra), 'supervised_tokens': sum(r.supervised_tokens for r in extra)}
