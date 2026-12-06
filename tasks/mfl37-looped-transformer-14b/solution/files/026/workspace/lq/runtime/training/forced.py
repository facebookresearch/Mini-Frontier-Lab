"""Budget-forcing rows derived from the admitted teacher rows only.

The grader cuts a response that has not closed its thinking, appends the ids of
"\\n</think>\\n\\n" and samples the answer.  The admitted rows never show that
situation, so a fraction of rows is repeated with the teacher's thinking cut at
a random point, the same header ids appended, and only the teacher's final
answer supervised (the cut thinking and the header carry no loss).
"""
from __future__ import annotations
from dataclasses import replace
import random

HEADER = (198, 151668, 271)
THINK_START, THINK_END = 151667, 151668


def add_forced_rows(view, *, fraction: float, seed: int, low: float = 0.35, high: float = 0.98):
    from data import TokenRow
    rng = random.Random(seed * 7919 + 13)
    wanted = int(round(len(view.rows) * fraction))
    order = list(range(len(view.rows)))
    rng.shuffle(order)
    extra = []
    for index in order:
        if len(extra) >= wanted:
            break
        row = view.rows[index]
        ids = row.input_ids
        if ids[row.completion_start] != THINK_START or ids.count(THINK_END) != 1:
            continue
        close = ids.index(THINK_END)
        if ids[close + 1] != 271:
            continue
        first = row.completion_start + 1
        length = close - first
        if length < 200:
            continue
        cut = first + int(length * rng.uniform(low, high))
        new = ids[:cut] + HEADER + ids[close + 2:]
        if len(new) > view.context_length or len(new) - (cut + len(HEADER)) < 2:
            continue
        extra.append(TokenRow(row.row_id + '#forced', row.problem_id, row.prompt_sha256, tuple(new),
                              cut + len(HEADER), row.source_record_sha256))
    return replace(view, rows=view.rows + tuple(extra))
