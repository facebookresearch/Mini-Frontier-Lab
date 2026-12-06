"""Shared layout for the parent and the recipe child.

The parent owns the training stream, held-out documents, the clock and the loss. The child imports
the deliverable and talks to the parent through one Unix socket (newline-delimited JSON) and three
memory-mapped files in the run directory:

  header.f64  float64[8]  written by the parent only: t0 (CLOCK_MONOTONIC, 0 = not started), budget_s
  batch.bin   uint16/int32 rows written by the parent: training rows or eval rows
  logits.f32  float32 [n_scored, vocab] written by the child in eval mode

CLOCK_MONOTONIC is system-wide on Linux, so both processes read the same clock.
"""

from __future__ import annotations

import json
import mmap
import os
import socket

import numpy as np

SEQ_LEN = 4096
HEADER_SLOTS = 8
H_T0, H_BUDGET = 0, 1

# Eval rows are sent in chunks of at most this many rows, and the logits file holds one chunk.
EVAL_ROWS_PER_CHUNK = 8


def send_msg(sock: socket.socket, obj: dict) -> None:
    sock.sendall((json.dumps(obj) + "\n").encode())


class LineReader:
    """Buffered newline-delimited JSON reader over a blocking socket."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.buf = b""

    def recv(self) -> dict | None:
        while b"\n" not in self.buf:
            chunk = self.sock.recv(1 << 16)
            if not chunk:
                return None
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line)


def create_mapped(path: str, nbytes: int, mode: int) -> tuple[mmap.mmap, int]:
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, mode)
    os.ftruncate(fd, nbytes)
    mm = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    return mm, fd


def open_mapped(path: str, writable: bool) -> mmap.mmap:
    fd = os.open(path, os.O_RDWR if writable else os.O_RDONLY)
    size = os.fstat(fd).st_size
    prot = mmap.PROT_READ | (mmap.PROT_WRITE if writable else 0)
    mm = mmap.mmap(fd, size, mmap.MAP_SHARED, prot)
    os.close(fd)
    return mm


def header_view(mm: mmap.mmap) -> np.ndarray:
    return np.frombuffer(mm, dtype=np.float64, count=HEADER_SLOTS)
