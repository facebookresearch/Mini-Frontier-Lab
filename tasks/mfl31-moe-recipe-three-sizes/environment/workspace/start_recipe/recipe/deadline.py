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
    """Observe completed timings once; publish one consistent snapshot to readers.

    Updates and loader calls have separate histories. A slow GPU update does not
    enlarge the wait allowed for joining the raw-batch producer. These observed
    bounds reserve time; they cannot predict an unobserved future stall.
    """

    def __init__(self, *, step_prior_s: float, save_reserve_s: float,
                 join_min_s: float = 1.0, window: int = 64, update_margin: float = 1.25):
        for name, value in (("step_prior_s", step_prior_s), ("save_reserve_s", save_reserve_s),
                            ("join_min_s", join_min_s), ("update_margin", update_margin)):
            self._duration(value, name)
        if type(window) is not int or window < 1 or update_margin < 1:
            raise ValueError("window must be positive and update_margin at least one")
        self.step_prior_s, self.save_reserve_s = step_prior_s, save_reserve_s
        self.join_min_s, self.window, self.update_margin = join_min_s, window, update_margin
        self._updates = deque(maxlen=window)
        self._fetches = deque(maxlen=window)
        self._completed = self._fetched = 0
        self._lock = threading.Lock()
        self._bounds = Bounds(step_prior_s, join_min_s)

    @staticmethod
    def _duration(value, name):
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")

    def _refresh(self):
        self._bounds = Bounds(
            max(self.step_prior_s, self.update_margin * max(self._updates, default=0.0)),
            max(self.join_min_s, 2.0 * max(self._fetches, default=0.0)),
        )
        return self._bounds

    def observe_update(self, completed_step: int, elapsed_s: float) -> Bounds:
        self._duration(elapsed_s, "completed update time")
        with self._lock:
            if type(completed_step) is not int or completed_step != self._completed + 1:
                raise ValueError("completed update observations must advance by exactly one")
            self._completed = completed_step
            self._updates.append(elapsed_s)
            return self._refresh()

    def observe_fetch(self, batch_index: int, elapsed_s: float) -> Bounds:
        self._duration(elapsed_s, "completed fetch time")
        with self._lock:
            if type(batch_index) is not int or batch_index != self._fetched:
                raise ValueError("fetch observations must be unique and in batch order")
            self._fetched += 1
            self._fetches.append(elapsed_s)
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
            raise ValueError("public remaining time must be finite")
        return remaining_s > self.dispatch_reserve_s()

    def fetch_timeout_s(self, remaining_s: float, cap_s: float) -> float:
        b = self.bounds
        return min(cap_s, max(0.0, remaining_s - self.save_reserve_s - b.join_s - b.update_s))

    def join_timeout_s(self, remaining_s: float) -> float:
        return min(self.bounds.join_s, max(0.0, remaining_s - self.save_reserve_s))

    def record(self) -> dict:
        with self._lock:
            return {"timing_window": self.window, "observed_updates": self._completed,
                    "observed_fetches": self._fetched, "update_bound_s": self._bounds.update_s,
                    "loader_join_bound_s": self._bounds.join_s,
                    "recent_update_max_s": max(self._updates, default=0.0),
                    "recent_fetch_max_s": max(self._fetches, default=0.0),
                    "update_window_first_step": max(1, self._completed - len(self._updates) + 1)}
