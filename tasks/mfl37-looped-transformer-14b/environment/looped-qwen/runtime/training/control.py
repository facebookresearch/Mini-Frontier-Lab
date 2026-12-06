"""Finite training clocks and resumable whole-update cursors.

No fixed scientific step count is imposed here. A finished epoch schedule and
a time-budget stop are distinct statuses, and neither resets the task clock.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
import time
from typing import Callable


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class TrainCursor:
    epoch: int = 0
    batch_index: int = 0
    optimizer_steps: int = 0
    seen_rows: int = 0
    supervised_tokens: int = 0
    input_tokens: int = 0

    def as_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, int]) -> "TrainCursor":
        _require(isinstance(value, dict) and set(value) == set(cls.__dataclass_fields__), "Cursor fields differ")
        _require(all(type(v) is int and v >= 0 for v in value.values()), "Invalid saved cursor counters")
        return cls(**value)

    def advance(self, plan, *, batches_in_epoch: int) -> "TrainCursor":
        """Call only after a successfully completed optimizer update."""
        _require(plan.epoch == self.epoch and plan.batch_index == self.batch_index, "Update is not at the saved cursor")
        _require(type(batches_in_epoch) is int and batches_in_epoch > self.batch_index, "Invalid epoch batch count")
        last = self.batch_index + 1 == batches_in_epoch
        return replace(self, epoch=self.epoch + int(last), batch_index=0 if last else self.batch_index + 1,
                       optimizer_steps=self.optimizer_steps + 1,
                       seen_rows=self.seen_rows + len(plan.row_indices),
                       supervised_tokens=self.supervised_tokens + plan.supervised_tokens,
                       input_tokens=self.input_tokens + plan.input_tokens)


def validate_cursor(cursor: TrainCursor, *, row_count: int, global_batch_size: int, target_epochs: int) -> None:
    _require(type(row_count) is int and row_count > 0 and type(global_batch_size) is int and global_batch_size > 0, "Invalid cursor schedule")
    _require(type(target_epochs) is int and target_epochs > 0, "Invalid target epochs")
    batches = math.ceil(row_count / global_batch_size)
    _require(0 <= cursor.epoch <= target_epochs, "Cursor is outside the epoch schedule")
    _require(0 <= cursor.batch_index < batches, "Cursor batch is outside its epoch")
    _require(cursor.epoch < target_epochs or cursor.batch_index == 0, "Completed cursor has a partial next epoch")
    _require(cursor.optimizer_steps == cursor.epoch * batches + cursor.batch_index, "Cursor update count differs from its epoch position")
    expected_rows = cursor.epoch * row_count + min(cursor.batch_index * global_batch_size, row_count)
    _require(cursor.seen_rows == expected_rows, "Cursor row count differs from its epoch position")
    _require(cursor.supervised_tokens >= cursor.seen_rows and cursor.input_tokens >= cursor.supervised_tokens,
             "Cursor token counters are inconsistent")


def cosine_learning_rate(step: int, *, total_steps: int, peak_lr: float = 4e-5, warmup_steps: int = 0, minimum_ratio: float = 0.0) -> float:
    _require(type(step) is int and step >= 0 and type(total_steps) is int and total_steps > 0, "Invalid learning-rate step")
    _require(type(warmup_steps) is int and 0 <= warmup_steps < total_steps, "Invalid warmup")
    _require(math.isfinite(peak_lr) and peak_lr > 0 and 0 <= minimum_ratio <= 1, "Invalid learning-rate bounds")
    if warmup_steps and step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    # step is zero-based and the last update receives the declared minimum.
    denominator = max(1, total_steps - warmup_steps - 1)
    fraction = min(1.0, max(0.0, (step - warmup_steps) / denominator))
    return peak_lr * (minimum_ratio + (1 - minimum_ratio) * 0.5 * (1 + math.cos(math.pi * fraction)))


class DeadlineClock:
    """An absolute deadline with a monotonic non-extension backstop.

    Resume passes the original start/end. No checkpoint resets the clock.
    Observed update costs are conservative estimates, not permission to cross
    the work cutoff. The resource owner must still enforce the hard deadline.
    """
    def __init__(self, *, start_epoch: float, end_epoch: float, reserve_seconds: float,
                 clock: Callable[[], float] = time.time, monotonic: Callable[[], float] = time.monotonic):
        values = (start_epoch, end_epoch, reserve_seconds, clock())
        _require(all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values), "Invalid deadline clock")
        _require(start_epoch <= values[3] < end_epoch, "Task deadline expired or starts in the future")
        _require(0 < end_epoch - start_epoch <= 12 * 3600, "Task clock exceeds twelve hours")
        _require(0 <= reserve_seconds < end_epoch - start_epoch, "Invalid final-save reserve")
        self.start_epoch = float(start_epoch)
        self.end_epoch = float(end_epoch)
        self.reserve_seconds = float(reserve_seconds)
        self.clock = clock
        self.monotonic = monotonic
        self._mono_started = monotonic()
        self._initial_remaining = end_epoch - values[3]
        self.max_update_seconds = 0.0
        self.max_save_seconds = 0.0

    def remaining(self) -> float:
        return min(self.end_epoch - self.clock(), self._initial_remaining - max(0.0, self.monotonic() - self._mono_started))

    def work_remaining(self) -> float:
        return self.remaining() - self.reserve_seconds

    def may_start_update(self, *, minimum_seconds: float = 30.0, margin: float = 1.25) -> bool:
        _require(math.isfinite(minimum_seconds) and minimum_seconds >= 0 and math.isfinite(margin) and margin >= 1, "Invalid update reserve")
        return self.work_remaining() > max(minimum_seconds, self.max_update_seconds * margin)

    def observe_update(self, seconds: float) -> None:
        _require(math.isfinite(seconds) and seconds >= 0, "Invalid observed update duration")
        self.max_update_seconds = max(self.max_update_seconds, seconds)

    def observe_save(self, seconds: float) -> None:
        _require(math.isfinite(seconds) and seconds >= 0, "Invalid observed save duration")
        self.max_save_seconds = max(self.max_save_seconds, seconds)
        # Existing reserve is never reduced. Future updates leave measured save
        # time plus a small safety margin if saving proved slower than planned.
        self.reserve_seconds = max(self.reserve_seconds, seconds * 1.25)

    def require_export_time(self, seconds: float = 0.0) -> None:
        _require(math.isfinite(seconds) and seconds >= 0, "Invalid export duration")
        if self.remaining() <= seconds:
            raise TimeoutError("Hard task deadline reached before export completed")

    def state(self) -> dict[str, float]:
        return {"start_epoch": self.start_epoch, "end_epoch": self.end_epoch,
                "reserve_seconds": self.reserve_seconds, "max_update_seconds": self.max_update_seconds,
                "max_save_seconds": self.max_save_seconds}


def stop_status(*, cursor: TrainCursor, target_epochs: int, budget_stop: bool) -> str:
    _require(type(target_epochs) is int and target_epochs > 0, "Invalid epoch target")
    if cursor.epoch == target_epochs and cursor.batch_index == 0:
        return "all_epochs_complete"
    if budget_stop:
        return "budget_complete"
    return "incomplete"
