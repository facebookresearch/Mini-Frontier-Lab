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
    """One producer; a credit bounds queued plus currently-fetching raw batches.

    The consumer may additionally hold one next batch while the current update
    runs. next_batch already returns an owned copy in the public shim. A blocked
    public RPC cannot be cancelled safely: close times out and the run must fail
    before saving; the parent's child-process cleanup then terminates the daemon.
    """

    def __init__(self, fetch, *, max_batches: int, depth: int, may_fetch):
        if max_batches < 1 or depth not in (1, 2):
            raise ValueError("prefetch requires positive max_batches and depth 1 or 2")
        self.fetch, self.max_batches, self.may_fetch = fetch, max_batches, may_fetch
        self._queue = queue.Queue(maxsize=depth)
        self._credits = threading.BoundedSemaphore(depth)
        self._stop = threading.Event()
        self._done = threading.Event()
        self._error = None
        self._thread = threading.Thread(target=self._run, name="start-raw-prefetch", daemon=True)
        self.fetched_batches = 0
        self.returned_batches = 0
        self.peak_reserved_batches = 0
        self._reserved = 0
        self._count_lock = threading.Lock()

    def start(self):
        self._thread.start()
        return self

    def _release(self):
        with self._count_lock:
            self._reserved -= 1
        self._credits.release()

    def _run(self):
        try:
            for index in range(self.max_batches):
                while not self._stop.is_set():
                    if self._credits.acquire(timeout=0.05):
                        break
                else:
                    return
                with self._count_lock:
                    self._reserved += 1
                    self.peak_reserved_batches = max(self.peak_reserved_batches, self._reserved)
                try:
                    allowed = not self._stop.is_set() and self.may_fetch()
                except BaseException:
                    self._release()
                    raise
                if not allowed:
                    self._release()
                    return
                start = time.monotonic()
                try:
                    tokens = self.fetch()
                except BaseException:
                    self._release()
                    raise
                self.fetched_batches += 1
                item = Batch(index, tokens, time.monotonic() - start)
                # A credit was acquired before the RPC, so this put cannot exceed
                # the total queued+fetching bound. Never wait on a full queue.
                self._queue.put_nowait(item)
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
                item = self._queue.get(timeout=min(0.05, max(0.0, deadline - time.monotonic())))
            except queue.Empty:
                if self._done.is_set() or time.monotonic() >= deadline:
                    return None
            else:
                try:
                    if item.index != self.returned_batches:
                        raise RuntimeError(f"prefetch order changed: expected {self.returned_batches}, got {item.index}")
                    # Publish completed-fetch timing before a producer can reuse
                    # this credit to decide whether another request fits.
                    if on_get is not None:
                        on_get(item)
                    self.returned_batches += 1
                finally:
                    self._release()
                return item

    def request_stop(self):
        self._stop.set()

    def close(self, timeout_s: float):
        self.request_stop()
        self._thread.join(timeout=max(0.0, timeout_s))
        if self._thread.is_alive():
            raise TimeoutError("raw-batch RPC did not finish before the bounded pre-save join")
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
            else:
                self._release()
        if self._error is not None:
            raise RuntimeError("raw-batch producer failed") from self._error

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()
