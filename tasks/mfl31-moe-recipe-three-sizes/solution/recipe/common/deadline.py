"""Deadline headroom from bounded histories of completed work and batch fetching."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import threading


@dataclass(frozen=True)
class Bounds:
    update_s: float
    join_s: float


class DeadlineHeadroom:
    def __init__(self, *, step_prior_s: float, save_reserve_s: float,
                 join_min_s: float = 0.5, window: int = 32, update_margin: float = 1.20):
        self.step_prior_s, self.save_reserve_s = step_prior_s, save_reserve_s
        self.join_min_s, self.window, self.update_margin = join_min_s, window, update_margin
        self._updates = deque(maxlen=window)
        self._fetches = deque(maxlen=window)
        self._completed = self._fetched = 0
        self._lock = threading.Lock()
        self._bounds = Bounds(step_prior_s, join_min_s)

    def _refresh(self):
        self._bounds = Bounds(
            max(self.step_prior_s * 0.85, self.update_margin * max(self._updates, default=self.step_prior_s)),
            max(self.join_min_s, 2.0 * max(self._fetches, default=0.0)),
        )
        return self._bounds

    def observe_update(self, completed_step: int, elapsed_s: float) -> Bounds:
        with self._lock:
            self._completed = completed_step
            self._updates.append(max(1e-4, float(elapsed_s)))
            return self._refresh()

    def observe_fetch(self, batch_index: int, elapsed_s: float) -> Bounds:
        with self._lock:
            self._fetched += 1
            self._fetches.append(max(1e-5, float(elapsed_s)))
            return self._refresh()

    @property
    def bounds(self) -> Bounds:
        with self._lock:
            return self._bounds

    def dispatch_reserve_s(self) -> float:
        b = self.bounds
        return self.save_reserve_s + b.join_s + 2.0 * b.update_s

    def can_dispatch(self, remaining_s: float) -> bool:
        if not math.isfinite(remaining_s):
            raise ValueError("remaining time must be finite")
        return remaining_s > self.dispatch_reserve_s()

    def fetch_timeout_s(self, remaining_s: float, cap_s: float) -> float:
        b = self.bounds
        return min(cap_s, max(0.0, remaining_s - self.save_reserve_s - b.join_s - b.update_s))

    def join_timeout_s(self, remaining_s: float) -> float:
        return min(max(self.bounds.join_s, 1.0), max(0.0, remaining_s - self.save_reserve_s * 0.5))
