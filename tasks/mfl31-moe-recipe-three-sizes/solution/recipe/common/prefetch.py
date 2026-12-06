"""Bounded raw-token prefetch; no JAX calls and no direct socket/file access."""
from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
import time


@dataclass(frozen=True)
class Batch:
    index: int
    tokens: object
    fetch_s: float


class BatchPrefetch:
    def __init__(self, fetch, *, max_batches: int, depth: int = 2, may_fetch=None):
        self.fetch, self.max_batches, self.may_fetch = fetch, max_batches, may_fetch
        self._queue = queue.Queue(maxsize=depth)
        self._credits = threading.BoundedSemaphore(depth)
        self._stop = threading.Event()
        self._done = threading.Event()
        self._error = None
        self._thread = threading.Thread(target=self._run, name="recipe-prefetch", daemon=True)
        self.fetched_batches = 0
        self.returned_batches = 0

    def start(self):
        self._thread.start()
        return self

    def _run(self):
        try:
            for index in range(self.max_batches):
                while not self._stop.is_set():
                    if self._credits.acquire(timeout=0.02):
                        break
                else:
                    return
                try:
                    allowed = not self._stop.is_set() and (self.may_fetch is None or self.may_fetch())
                except BaseException:
                    self._credits.release()
                    raise
                if not allowed:
                    self._credits.release()
                    return
                start = time.monotonic()
                try:
                    tokens = self.fetch()
                except BaseException:
                    self._credits.release()
                    raise
                self.fetched_batches += 1
                self._queue.put_nowait(Batch(index, tokens, time.monotonic() - start))
                if self._stop.is_set():
                    return
        except BaseException as error:
            self._error = error
        finally:
            self._done.set()

    def get(self, timeout_s: float, *, on_get=None) -> Batch | None:
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            if self._error is not None:
                raise RuntimeError("raw-batch producer failed") from self._error
            try:
                item = self._queue.get(timeout=min(0.02, max(0.0, deadline - time.monotonic())))
            except queue.Empty:
                if self._done.is_set() or time.monotonic() >= deadline:
                    return None
            else:
                try:
                    if item.index != self.returned_batches:
                        raise RuntimeError(f"prefetch order mismatch: expected {self.returned_batches}, got {item.index}")
                    if on_get is not None:
                        on_get(item)
                    self.returned_batches += 1
                finally:
                    self._credits.release()
                return item

    def request_stop(self):
        self._stop.set()

    def close(self, timeout_s: float):
        self.request_stop()
        self._thread.join(timeout=max(0.0, timeout_s))
        if self._thread.is_alive():
            raise TimeoutError("raw-batch RPC did not finish before pre-save join")
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
            else:
                self._credits.release()
        if self._error is not None:
            raise RuntimeError("raw-batch producer failed") from self._error
