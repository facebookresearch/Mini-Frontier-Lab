"""Compact, request-isolated metadata for a selected-token second pass.

This module deliberately does not import vLLM. The caller must check that the
metadata object is vLLM 0.32.0's FLASH_ATTN metadata, and must disable sliding
windows, prefix caching, DCP, speculative decoding and CUDA graphs. This module
checks the pinned dataclass schema and the batch/cache invariants that are visible
here. Request lifecycle/continuity belongs to the caller's trace ledger.

Every second-pass Attention owns a separate, native-allocated KV cache. Its block
table has capacity for the original request length, but only selected tokens are
written, packed into a prefix. ``original_positions`` must still be used for
RoPE; ``compact_positions`` are exclusively KV addresses. The caller installs
both returned objects in ForwardContext.attn_metadata and .slot_mapping.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any, Sequence

import torch


VLLM_VERSION = "0.32.0"
FLASH_METADATA_FIELDS = (
    "num_actual_tokens", "max_query_len", "query_start_loc", "max_seq_len",
    "seq_lens", "block_table", "slot_mapping", "max_dcp_context_kv_len",
    "dcp_context_kv_lens", "num_decode_reqs", "num_prefill_reqs",
    "num_decode_tokens", "num_prefill_tokens", "scheduler_metadata",
    "max_num_splits", "causal", "mm_prefix_query_range_tensor",
    "rswa_prefix_lens", "rswa_window", "rswa_window_tensor",
)


@dataclass(frozen=True, slots=True)
class SelectionPlan:
    """Immutable CPU description of one scheduled batch's selected subsequence."""

    request_ids: tuple[str, ...]
    base_query_start_loc: tuple[int, ...]
    base_positions: tuple[int, ...]
    base_seq_lens: tuple[int, ...]
    previous_selected_counts: tuple[int, ...]
    next_selected_counts: tuple[int, ...]
    selected_indices: tuple[int, ...]
    selected_request_rows: tuple[int, ...]
    active_request_rows: tuple[int, ...]
    active_request_ids: tuple[str, ...]
    query_counts: tuple[int, ...]
    query_start_loc: tuple[int, ...]
    seq_lens: tuple[int, ...]
    compact_positions: tuple[int, ...]
    original_positions: tuple[int, ...]

    @property
    def num_actual_tokens(self) -> int:
        return len(self.selected_indices)


def _integers(values: Sequence[int], name: str) -> tuple[int, ...]:
    result = tuple(values)
    if any(type(value) is not int for value in result):
        raise ValueError(f"{name} must contain Python integers, excluding bool")
    return result


def make_selection_plan(
    request_ids: Sequence[str],
    query_start_loc: Sequence[int],
    positions: Sequence[int],
    selected: Sequence[bool],
    previous_selected_counts: Sequence[int],
) -> SelectionPlan:
    """Plan a subsequence without doing hidden second-pass work.

    The input batch has one nonempty contiguous chunk per unique request. A chunk
    may begin at any absolute position, but prior selected counts cannot exceed
    the count of original tokens preceding it. The request ledger must separately
    verify that the chunk immediately follows that request's committed history.
    """
    request_ids = tuple(request_ids)
    query_start_loc = _integers(query_start_loc, "query_start_loc")
    positions = _integers(positions, "positions")
    previous_selected_counts = _integers(previous_selected_counts, "previous_selected_counts")
    selected = tuple(selected)
    if not request_ids or any(type(r) is not str or not r for r in request_ids):
        raise ValueError("request_ids must be nonempty unique strings")
    if len(set(request_ids)) != len(request_ids):
        raise ValueError("request_ids must be unique")
    if (len(query_start_loc) != len(request_ids) + 1
            or query_start_loc[0] != 0
            or query_start_loc[-1] != len(positions)
            or any(a >= b for a, b in zip(query_start_loc, query_start_loc[1:]))):
        raise ValueError("query_start_loc must partition nonempty request chunks")
    if len(selected) != len(positions) or any(type(s) is not bool for s in selected):
        raise ValueError("selected must contain one Python bool per input token")
    if len(previous_selected_counts) != len(request_ids):
        raise ValueError("one previous_selected_count is required per request")
    if any(p < 0 for p in positions):
        raise ValueError("positions must be nonnegative")

    base_seq_lens, next_counts, selected_indices, selected_rows = [], [], [], []
    active_rows, active_ids, query_counts, compact_qstart = [], [], [], [0]
    seq_lens, compact_positions, original_positions = [], [], []
    for row, request_id in enumerate(request_ids):
        start, end = query_start_loc[row:row + 2]
        chunk = positions[start:end]
        if any(b != a + 1 for a, b in zip(chunk, chunk[1:])):
            raise ValueError(f"positions for {request_id!r} are not a contiguous chunk")
        prior = previous_selected_counts[row]
        if prior < 0 or prior > chunk[0]:
            raise ValueError(f"previous selected count for {request_id!r} exceeds its history")
        indices = [i for i in range(start, end) if selected[i]]
        count = len(indices)
        base_seq_lens.append(chunk[-1] + 1)
        next_counts.append(prior + count)
        if not count:
            continue
        selected_indices.extend(indices)
        selected_rows.extend([row] * count)
        active_rows.append(row)
        active_ids.append(request_id)
        query_counts.append(count)
        compact_qstart.append(compact_qstart[-1] + count)
        seq_lens.append(prior + count)
        compact_positions.extend(range(prior, prior + count))
        original_positions.extend(positions[i] for i in indices)
    return SelectionPlan(
        request_ids, query_start_loc, positions, tuple(base_seq_lens),
        previous_selected_counts, tuple(next_counts), tuple(selected_indices),
        tuple(selected_rows), tuple(active_rows), tuple(active_ids),
        tuple(query_counts), tuple(compact_qstart), tuple(seq_lens),
        tuple(compact_positions), tuple(original_positions),
    )


def _check_tensor(value: Any, name: str, ndim: int) -> torch.Tensor:
    if (not isinstance(value, torch.Tensor) or value.ndim != ndim
            or value.dtype not in (torch.int32, torch.int64)):
        raise ValueError(f"{name} must be a rank-{ndim} int32/int64 tensor")
    return value


def _tuple(tensor: torch.Tensor) -> tuple[int, ...]:
    return tuple(tensor.detach().cpu().tolist())


def _validate_plan(plan: SelectionPlan) -> None:
    # Frozen dataclasses can still be constructed directly or via replace(). Do
    # not let an inconsistent derived index use Python/PyTorch negative indexing
    # to silently select another request's cache page.
    for field in fields(plan):
        values = getattr(plan, field.name)
        if type(values) is not tuple:
            raise ValueError("SelectionPlan fields must be immutable tuples")
        if field.name not in ("request_ids", "active_request_ids"):
            _integers(values, f"SelectionPlan.{field.name}")
    count = len(plan.base_positions)
    if any(i < 0 or i >= count for i in plan.selected_indices):
        raise ValueError("SelectionPlan selected indices are outside the input")
    indices = set(plan.selected_indices)
    canonical = make_selection_plan(
        plan.request_ids, plan.base_query_start_loc, plan.base_positions,
        [i in indices for i in range(count)], plan.previous_selected_counts,
    )
    if plan != canonical:
        raise ValueError("SelectionPlan derived fields differ from its canonical selection")


def derive_flash_metadata(
    base_metadata: Any, plan: SelectionPlan, block_size: int,
) -> tuple[Any | None, torch.Tensor]:
    """Return fresh FLASH_ATTN metadata and its matching KV-update slot map.

    ``(None, empty_slots)`` means no token chose depth 2. Do not invoke Attention
    in that case. This eager implementation synchronizes small metadata tensors
    to CPU for fail-closed validation; its overhead needs a GPU measurement.
    """
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("block_size must be a positive Python integer")
    if not is_dataclass(base_metadata) or isinstance(base_metadata, type):
        raise ValueError("expected the pinned FLASH_ATTN metadata dataclass")
    if tuple(f.name for f in fields(base_metadata)) != FLASH_METADATA_FIELDS:
        raise ValueError("unsupported FLASH_ATTN metadata schema; requires vLLM 0.32.0")
    if base_metadata.causal is not True:
        raise ValueError("selected-token loop requires ordinary causal attention")
    # Pinned vLLM 0.32's builder emits integer zero with DCP disabled;
    # the dataclass's unused default is None. Neither sentinel enables DCP.
    dcp_max = base_metadata.max_dcp_context_kv_len
    if dcp_max is not None and (type(dcp_max) is not int or dcp_max != 0):
        raise ValueError("unsupported FLASH_ATTN feature: max_dcp_context_kv_len")
    for name in ("num_decode_reqs", "num_prefill_reqs",
                 "num_decode_tokens", "num_prefill_tokens"):
        value = getattr(base_metadata, name)
        if type(value) is not int or value != 0:
            raise ValueError(f"unsupported FLASH_ATTN DCP split count: {name}")
    for name in (
        "dcp_context_kv_lens",
        "mm_prefix_query_range_tensor", "rswa_prefix_lens", "rswa_window",
        "rswa_window_tensor",
    ):
        if getattr(base_metadata, name) is not None:
            raise ValueError(f"unsupported FLASH_ATTN feature: {name}")
    if not isinstance(plan, SelectionPlan):
        raise ValueError("plan must be a SelectionPlan")
    _validate_plan(plan)

    qstart = _check_tensor(base_metadata.query_start_loc, "query_start_loc", 1)
    seq_lens = _check_tensor(base_metadata.seq_lens, "seq_lens", 1)
    table = _check_tensor(base_metadata.block_table, "block_table", 2)
    slots = _check_tensor(base_metadata.slot_mapping, "slot_mapping", 1)
    if any(t.device != table.device for t in (qstart, seq_lens, slots)):
        raise ValueError("FLASH_ATTN metadata tensors must share one device")
    if (type(base_metadata.num_actual_tokens) is not int
            or base_metadata.num_actual_tokens != len(plan.base_positions)
            or len(slots) != len(plan.base_positions)):
        raise ValueError("metadata token count differs from the selection input")
    if _tuple(qstart) != plan.base_query_start_loc:
        raise ValueError("metadata query_start_loc differs from the selection input")
    if _tuple(seq_lens) != plan.base_seq_lens:
        raise ValueError("metadata seq_lens differs from original absolute positions")
    if table.shape[0] != len(plan.request_ids):
        raise ValueError("block_table must have exactly one row per input request")
    if (type(base_metadata.max_query_len) is not int
            or base_metadata.max_query_len < max(
                b - a for a, b in zip(plan.base_query_start_loc, plan.base_query_start_loc[1:]))
            or type(base_metadata.max_seq_len) is not int
            or base_metadata.max_seq_len < max(plan.base_seq_lens)):
        raise ValueError("metadata max lengths are smaller than the actual batch")

    # Read only the table entries required for the original batch. Validating the
    # original slot mapping catches a wrong KV-group table or wrong block size.
    table_cpu = table.detach().cpu()
    original_slots = []
    for row, (start, end) in enumerate(zip(
        plan.base_query_start_loc, plan.base_query_start_loc[1:]
    )):
        for original_position in plan.base_positions[start:end]:
            page, offset = divmod(original_position, block_size)
            if page >= table.shape[1]:
                raise ValueError("block_table lacks capacity for the original input")
            block = int(table_cpu[row, page])
            if block <= 0:
                raise ValueError("original query references an unallocated/padding KV block")
            original_slots.append(block * block_size + offset)
    if tuple(original_slots) != _tuple(slots):
        raise ValueError("original slot_mapping does not match block_table and positions")

    # A write must not alias any other live selected prefix, including an inactive
    # request in this batch. Prefix-cache sharing is explicitly unsupported.
    used_blocks: set[int] = set()
    for row, count in enumerate(plan.next_selected_counts):
        pages = (count + block_size - 1) // block_size
        if pages > table.shape[1]:
            raise ValueError("block_table lacks capacity for the selected prefix")
        for block_value in table_cpu[row, :pages].tolist():
            block = int(block_value)
            if block <= 0 or block in used_blocks:
                raise ValueError("selected prefixes reference a padding or aliased KV block")
            used_blocks.add(block)
    if not plan.num_actual_tokens:
        return None, slots.new_empty((0,))

    active_rows = torch.tensor(plan.active_request_rows, device=table.device, dtype=torch.long)
    selected_rows = torch.tensor(plan.selected_request_rows, device=table.device, dtype=torch.long)
    compact_positions = torch.tensor(plan.compact_positions, device=table.device, dtype=torch.long)
    selected_blocks = table[selected_rows, compact_positions // block_size].to(torch.int64)
    selected_slots64 = selected_blocks * block_size + compact_positions % block_size
    if slots.dtype == torch.int32 and int(selected_slots64.max()) > torch.iinfo(torch.int32).max:
        raise ValueError("selected KV slot would overflow int32 slot_mapping")
    selected_slots = selected_slots64.to(slots.dtype)
    new_metadata = replace(
        base_metadata,
        num_actual_tokens=plan.num_actual_tokens,
        max_query_len=max(plan.query_counts),
        query_start_loc=qstart.new_tensor(plan.query_start_loc),
        max_seq_len=max(plan.seq_lens),
        seq_lens=seq_lens.new_tensor(plan.seq_lens),
        block_table=table.index_select(0, active_rows),
        slot_mapping=selected_slots,
        max_dcp_context_kv_len=0,
        dcp_context_kv_lens=None,
        num_decode_reqs=0,
        num_prefill_reqs=0,
        num_decode_tokens=0,
        num_prefill_tokens=0,
        scheduler_metadata=None,
        max_num_splits=0,
        causal=True,
        mm_prefix_query_range_tensor=None,
        rswa_prefix_lens=None,
        rswa_window=None,
        rswa_window_tensor=None,
    )
    return new_metadata, selected_slots
