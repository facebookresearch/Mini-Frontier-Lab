"""Token-budget packing of one optimizer update's rows into rank-aligned microbatches.

The stock schedule runs one row per microbatch, so each update pays sixteen rounds of
per-block FSDP parameter gathers and gradient reductions per rank. Here the same rows of
the same global batch are grouped into right-padded microbatches of at most `budget`
padded tokens. Every rank executes the same number of microbatches (FSDP collectives stay
aligned) and adjacent-length packs share a slot, so ranks finish together. The summed
token loss, and therefore the update, is mathematically unchanged.
"""
from __future__ import annotations
import math


def packed_microbatches(view, plan, rank: int, world: int, budget: int, max_rows: int = 16):
    from data import MicrobatchPlan
    length = lambda i: len(view.rows[i].input_ids)
    rows = sorted(plan.row_indices, key=lambda i: (-length(i), i))
    packs, current, longest = [], [], 0
    for index in rows:
        if current and ((len(current) + 1) * longest > budget or len(current) >= max_rows):
            packs.append(current); current = []
        if not current:
            longest = length(index)
        current.append(index)
    if current:
        packs.append(current)
    slots = math.ceil(len(packs) / world)
    # Fill the last slot by splitting the packs with the most rows; no dummy forward is needed.
    while len(packs) < slots * world:
        packs.sort(key=lambda p: (-len(p), -length(p[0]), p[0]))
        if len(packs[0]) < 2:
            break
        big = packs.pop(0)
        packs += [big[0::2], big[1::2]]
    packs.sort(key=lambda p: (-len(p) * length(p[0]), p[0]))
    packs += [[None]] * (slots * world - len(packs))
    if sorted(i for p in packs for i in p if i is not None) != sorted(plan.row_indices):
        raise ValueError('Packed microbatches do not cover the batch exactly once')
    return tuple(MicrobatchPlan(tuple(packs[slot * world + rank]), plan.supervised_tokens) for slot in range(slots))
