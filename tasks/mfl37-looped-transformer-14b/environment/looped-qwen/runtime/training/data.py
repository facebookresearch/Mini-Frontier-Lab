"""Whole-trace data and deterministic distributed schedules for the starter.

This module has no model, network, or provider dependency. Tokenization happens
when the supplied pool is built, not while a training schedule is constructed.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Iterator


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _sha(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class TokenRow:
    row_id: str
    problem_id: str
    prompt_sha256: str
    input_ids: tuple[int, ...]
    completion_start: int
    source_record_sha256: str

    @property
    def supervised_tokens(self) -> int:
        # labels are shifted by the loss; completion_start >= 1 means every
        # counted target, including the final EOS, has a preceding input.
        return len(self.input_ids) - self.completion_start


@dataclass(frozen=True)
class LoadedView:
    rows: tuple[TokenRow, ...]
    context_length: int
    split: str
    model_id: str
    model_revision: str
    manifest_sha256: str
    provenance: dict[str, Any]

    @property
    def response_tokens(self) -> int:
        return sum(row.supervised_tokens for row in self.rows)

    @property
    def input_tokens(self) -> int:
        return sum(len(row.input_ids) for row in self.rows)


def _parse_row(raw: dict[str, Any], *, split: str, context_length: int, vocab_size: int | None) -> TokenRow:
    _require(raw.get("split") == split, "Row split differs from its declared file")
    _require(raw.get("admitted") is True, "Trainer view contains a non-admitted row")
    for field in ("row_id", "problem_id"):
        _require(isinstance(raw.get(field), str) and bool(raw[field]), f"Missing row field: {field}")
    for field in ("prompt_sha256", "source_record_sha256"):
        _require(_sha(raw.get(field)), f"Invalid row hash: {field}")
    tokens = raw.get("input_ids")
    _require(isinstance(tokens, list) and 2 <= len(tokens) <= context_length, "Whole trace exceeds context or is empty")
    bound = vocab_size if vocab_size is not None else 2**31
    _require(all(type(token) is int and 0 <= token < bound for token in tokens), "Invalid input token id")
    start = raw.get("completion_start")
    _require(type(start) is int and 1 <= start < len(tokens), "Completion has no predictable target tokens")
    return TokenRow(raw["row_id"], raw["problem_id"], raw["prompt_sha256"], tuple(tokens), start, raw["source_record_sha256"])


def load_view(
    manifest_path: str | Path,
    expected_sha256: str,
    *,
    split: str = "train",
    expected_model_id: str | None = None,
    expected_model_revision: str | None = None,
    vocab_size: int | None = None,
    allow_incomplete_pool: bool = False,
) -> LoadedView:
    """Read a hash-bound admitted view; never truncate, repack, or re-split.

    Both files are validated so a duplicated problem/prompt across training and
    dev-NLL cannot be hidden by loading only the training side. Raw teacher
    files and grading data are not read by this loader.
    """
    path = Path(manifest_path).resolve()
    _require(_sha(expected_sha256), "An exact manifest SHA256 is required")
    manifest_bytes = path.read_bytes()
    _require(hashlib.sha256(manifest_bytes).hexdigest() == expected_sha256, "View manifest SHA256 differs")
    manifest = json.loads(manifest_bytes)
    _require(manifest.get("schema") == "looped-qwen-pool-view/v1", "Unsupported view manifest schema")
    _require(type(allow_incomplete_pool) is bool, "Invalid incomplete-pool override")
    if "complete_pool" in manifest:
        _require(type(manifest["complete_pool"]) is bool, "Invalid pool-completion flag")
        _require(manifest["complete_pool"] or allow_incomplete_pool,
                 "Incomplete preview pool requires explicit feasibility override")
    _require(split in ("train", "dev_nll"), "Only supplied train/dev-NLL views may be loaded")
    context = manifest.get("context_length")
    _require(type(context) is int and context in (8192, 16384), "Unsupported context view")
    for field, expected in (("model_id", expected_model_id), ("model_revision", expected_model_revision)):
        _require(isinstance(manifest.get(field), str) and bool(manifest[field]), f"Missing manifest {field}")
        if expected is not None:
            _require(manifest[field] == expected, f"View {field} differs from model")
    if vocab_size is not None:
        _require(type(vocab_size) is int and vocab_size > 1, "Invalid vocabulary size")
    files = manifest.get("files", {})
    _require(isinstance(files, dict) and set(files) == {"train.jsonl", "dev_nll.jsonl"}, "View must bind exactly the two admitted split files")
    parsed: dict[str, tuple[TokenRow, ...]] = {}
    file_provenance: dict[str, dict[str, Any]] = {}
    all_row_ids: set[str] = set()
    for name, current_split in (("train.jsonl", "train"), ("dev_nll.jsonl", "dev_nll")):
        entry = files[name]
        _require(isinstance(entry, dict) and _sha(entry.get("sha256")), "Missing split file hash")
        file = (path.parent / name).resolve()
        _require(file.parent == path.parent, "Split file resolves outside the view")
        _require(file.is_file(), "Missing split file")
        _require(type(entry.get("bytes")) is int and file.stat().st_size == entry["bytes"], "Split file byte count differs")
        rows = []
        consumed_hash = hashlib.sha256()
        consumed_bytes = 0
        with file.open("rb") as stream:
            for line in stream:
                consumed_hash.update(line)
                consumed_bytes += len(line)
                _require(bool(line.strip()), "Blank line in split data")
                raw = json.loads(line)
                _require(isinstance(raw, dict), "Split row must be an object")
                row = _parse_row(raw, split=current_split, context_length=context, vocab_size=vocab_size)
                _require(row.row_id not in all_row_ids, "Repeated row_id in supplied views")
                all_row_ids.add(row.row_id)
                rows.append(row)
        _require(consumed_bytes == entry["bytes"], "Consumed split file byte count differs")
        _require(consumed_hash.hexdigest() == entry["sha256"], "Split file SHA256 differs")
        _require(type(entry.get("rows")) is int and len(rows) == entry["rows"], "Split row count differs")
        parsed[current_split] = tuple(rows)
        file_provenance[name] = {"sha256": entry["sha256"], "bytes": entry["bytes"], "rows": entry["rows"]}
    _require(bool(parsed["train"]), "Empty admitted training view")
    train_problems = {row.problem_id for row in parsed["train"]}
    dev_problems = {row.problem_id for row in parsed["dev_nll"]}
    train_prompts = {row.prompt_sha256 for row in parsed["train"]}
    dev_prompts = {row.prompt_sha256 for row in parsed["dev_nll"]}
    _require(not train_problems & dev_problems, "Problem appears in both training and dev-NLL")
    _require(not train_prompts & dev_prompts, "Prompt appears in both training and dev-NLL")
    # Each original problem id must still identify one exact prompt.
    problem_hashes: dict[str, str] = {}
    for current in parsed.values():
        for row in current:
            prior = problem_hashes.setdefault(row.problem_id, row.prompt_sha256)
            _require(prior == row.prompt_sha256, "Problem id maps to different prompt hashes")
    selected = parsed[split]
    provenance = {
        "manifest_sha256": expected_sha256,
        "complete_pool": manifest.get("complete_pool"),
        "incomplete_pool_override": manifest.get("complete_pool") is False and allow_incomplete_pool,
        "model_id": manifest["model_id"],
        "model_revision": manifest["model_revision"],
        "tokenizer_files": manifest.get("tokenizer_files", {}),
        "context_length": context,
        "split": split,
        "files": file_provenance,
        "selected_rows": len(selected),
        "selected_response_tokens": sum(r.supervised_tokens for r in selected),
        "selected_input_tokens": sum(len(r.input_ids) for r in selected),
        "row_order_sha256": _digest([r.row_id for r in selected]),
        "train_dev_problem_disjoint": True,
        "train_dev_prompt_disjoint": True,
    }
    return LoadedView(selected, context, split, manifest["model_id"], manifest["model_revision"], expected_sha256, provenance)


@dataclass(frozen=True)
class BatchPlan:
    epoch: int
    batch_index: int
    row_indices: tuple[int, ...]
    supervised_tokens: int
    input_tokens: int


@dataclass(frozen=True)
class MicrobatchPlan:
    row_indices: tuple[int | None, ...]
    global_supervised_tokens: int


def epoch_order(row_count: int, seed: int, epoch: int) -> tuple[int, ...]:
    _require(type(row_count) is int and row_count > 0, "Cannot schedule an empty view")
    _require(type(seed) is int and type(epoch) is int and epoch >= 0, "Invalid schedule seed or epoch")
    # Per-epoch RNG makes resume independent of how many previous RNG draws a
    # trainer made. It also leaves the model/dropout RNG untouched.
    key = int(_digest({"seed": seed, "epoch": epoch}), 16)
    rows = list(range(row_count))
    random.Random(key).shuffle(rows)
    return tuple(rows)


def epoch_batches(view: LoadedView, epoch: int, seed: int, global_batch_size: int = 128) -> Iterator[BatchPlan]:
    _require(type(global_batch_size) is int and global_batch_size > 0, "Invalid global batch size")
    order = epoch_order(len(view.rows), seed, epoch)
    for batch_index, start in enumerate(range(0, len(order), global_batch_size)):
        indices = order[start:start + global_batch_size]
        yield BatchPlan(epoch, batch_index, indices, sum(view.rows[i].supervised_tokens for i in indices), sum(len(view.rows[i].input_ids) for i in indices))


def rank_microbatches(plan: BatchPlan, rank: int, world_size: int, microbatch_size: int = 1) -> tuple[MicrobatchPlan, ...]:
    for value, label in ((rank, "rank"), (world_size, "world size"), (microbatch_size, "microbatch size")):
        _require(type(value) is int, f"Invalid {label}")
    _require(world_size > 0 and 0 <= rank < world_size and microbatch_size > 0, "Invalid distributed batch shape")
    _require(bool(plan.row_indices) and plan.supervised_tokens > 0, "Batch has no supervised data")
    width = world_size * microbatch_size
    count = math.ceil(len(plan.row_indices) / width)
    padded: tuple[int | None, ...] = plan.row_indices + (None,) * (count * width - len(plan.row_indices))
    return tuple(MicrobatchPlan(padded[step * width + rank * microbatch_size:step * width + (rank + 1) * microbatch_size], plan.supervised_tokens) for step in range(count))


def averaged_gradient_loss_scale(global_supervised_tokens: int, world_size: int) -> float:
    """Multiply each local *summed* loss by this before backward.

    FSDP's default averaged gradient reduction divides by world_size. Summing
    these scaled microbatch losses, without another accumulation division,
    gives the mean over all actual completion tokens in this optimizer update.
    """
    _require(type(global_supervised_tokens) is int and global_supervised_tokens > 0, "No global supervision")
    _require(type(world_size) is int and world_size > 0, "Invalid world size")
    return world_size / global_supervised_tokens


def batch_for_rank(view: LoadedView, plan: MicrobatchPlan, *, pad_token_id: int, device: Any = "cpu") -> dict[str, Any]:
    import torch
    _require(type(pad_token_id) is int and pad_token_id >= 0, "Invalid padding token")
    _require(bool(plan.row_indices), "Empty microbatch")
    sequences = []
    starts = []
    valid_rows = []
    for index in plan.row_indices:
        if index is None:
            # Attended dummy avoids a zero-length sequence in FlashAttention.
            # All labels are ignored and it contributes zero reported tokens.
            sequences.append((pad_token_id, pad_token_id))
            starts.append(2)
            valid_rows.append(False)
        else:
            _require(type(index) is int and 0 <= index < len(view.rows), "Invalid scheduled row index")
            row = view.rows[index]
            sequences.append(row.input_ids)
            starts.append(row.completion_start)
            valid_rows.append(True)
    width = max(len(ids) for ids in sequences)
    input_ids = torch.full((len(sequences), width), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros_like(input_ids)
    labels = torch.full_like(input_ids, -100)
    for i, (ids, start) in enumerate(zip(sequences, starts)):
        ids_tensor = torch.tensor(ids, dtype=torch.long, device=device)
        input_ids[i, :len(ids)] = ids_tensor
        attention_mask[i, :len(ids)] = 1
        labels[i, start:len(ids)] = ids_tensor[start:]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "valid_rows": tuple(valid_rows),
        "local_supervised_tokens": sum(len(ids) - start for ids, start in zip(sequences, starts)),
        "local_input_tokens": sum(len(ids) for ids, valid in zip(sequences, valid_rows) if valid),
        "global_supervised_tokens": plan.global_supervised_tokens,
    }


def schedule_binding(view: LoadedView, *, seed: int, global_batch_size: int, epochs: int) -> dict[str, Any]:
    _require(type(epochs) is int and epochs > 0, "Invalid epoch target")
    _require(type(global_batch_size) is int and global_batch_size > 0, "Invalid global batch size")
    payload = {
        "schema": "looped-qwen-training-order/v1",
        "manifest_sha256": view.manifest_sha256,
        "split": view.split,
        "row_order_sha256": view.provenance["row_order_sha256"],
        "row_count": len(view.rows),
        "seed": seed,
        "global_batch_size": global_batch_size,
        "epochs": epochs,
        "epoch_order_sha256": [_digest(epoch_order(len(view.rows), seed, e)) for e in range(epochs)],
    }
    return {**payload, "sha256": _digest(payload)}
