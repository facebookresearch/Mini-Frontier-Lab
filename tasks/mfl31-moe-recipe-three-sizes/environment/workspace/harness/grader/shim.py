"""Child-side shim: the only route from a recipe to training data, the clock and the final save.

Nothing here is trusted by the parent. The parent enforces the rules from outside: it serves rows in
fixed order, kills the process group at t0 + budget, and computes losses from returned logits.
"""

from __future__ import annotations

import os
import socket
import threading
import time

import numpy as np

from grader import protocol as P

FINAL_NAME = "final_params.npz"


class Shim:
    def __init__(self, *, sock_fd: int, rundir: str, outdir: str, mode: str, rung: str, seed: int, vocab: int,
                 eos_id: int, bos_id: int):
        self.sock = socket.socket(fileno=sock_fd)
        self.reader = P.LineReader(self.sock)
        self.rundir, self.outdir = rundir, outdir
        self.mode, self.rung, self.seed = mode, rung, seed
        self.vocab, self.eos_id, self.bos_id = vocab, eos_id, bos_id
        self._header = P.open_mapped(os.path.join(rundir, "header.f64"), writable=False)
        self._hdr = P.header_view(self._header)
        self._batch = P.open_mapped(os.path.join(rundir, "batch.bin"), writable=False)
        self._lock = threading.Lock()
        self._rng = np.random.default_rng(seed + 7_919)

    # ---- clock -------------------------------------------------------------------------------
    def started(self) -> bool:
        return float(self._hdr[P.H_T0]) > 0.0

    def time_remaining(self) -> float:
        t0, budget = float(self._hdr[P.H_T0]), float(self._hdr[P.H_BUDGET])
        if t0 <= 0.0:
            return budget
        return t0 + budget - time.monotonic()

    def progress(self) -> float:
        t0, budget = float(self._hdr[P.H_T0]), float(self._hdr[P.H_BUDGET])
        if t0 <= 0.0:
            return 0.0
        return min(1.0, max(0.0, (time.monotonic() - t0) / budget))

    def budget(self) -> float:
        return float(self._hdr[P.H_BUDGET])

    # ---- data --------------------------------------------------------------------------------
    def next_batch(self, b: int) -> np.ndarray:
        """Next `b` training rows in the fixed order (uint16 [b, 4096]). The first call starts the clock."""
        if self.mode != "train":
            raise RuntimeError("next_batch is only available in train mode")
        with self._lock:
            P.send_msg(self.sock, {"op": "next", "b": int(b)})
            reply = self.reader.recv()
            if reply is None or "error" in reply:
                raise RuntimeError(f"parent refused batch: {reply}")
            n = reply["b"]
            view = np.frombuffer(self._batch, dtype=np.uint16, count=n * P.SEQ_LEN).reshape(n, P.SEQ_LEN)
            return view.copy()

    def synthetic_batch(self, b: int) -> np.ndarray:
        """Random tokens of the training shape, for compiling and profiling before the clock starts."""
        return self._rng.integers(0, self.vocab, size=(b, P.SEQ_LEN), dtype=np.uint16)

    def segment_ids(self, tokens: np.ndarray) -> np.ndarray:
        """Document index within each row, incrementing after every EOS (Levanter's convention)."""
        is_eos = (tokens == self.eos_id).astype(np.int32)
        seg = np.cumsum(is_eos, axis=-1) - is_eos
        return seg.astype(np.int32)

    # ---- saving ------------------------------------------------------------------------------
    def save_final(self, tree) -> str:
        """Atomically write the evaluation parameters. The last complete save before the deadline is the model."""
        import jax

        leaves = jax.tree_util.tree_flatten_with_path(tree)[0]
        arrays = {}
        for i, (path, leaf) in enumerate(leaves):
            arrays[f"{i:05d}|{jax.tree_util.keystr(path)}"] = np.asarray(leaf)
        tmp = os.path.join(self.outdir, f".tmp_final_{os.getpid()}_{time.monotonic_ns()}.npz")
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
            fh.flush()
        # No fsync: the parent snapshots the file right after the kill and the page cache outlives this process,
        # so durability buys nothing here. fsync made the save as slow as the node's disk, enough for a
        # large save to miss its deadline. The atomic rename still guarantees a complete file.
        final = os.path.join(self.outdir, FINAL_NAME)
        os.replace(tmp, final)
        return final

    def save_cache(self, tree) -> str:
        """Decode check: write the decode cache (any pytree of arrays) for the parent to measure and to reload
        with load_cache. bfloat16 leaves are stored as their 16-bit patterns."""
        import jax

        arrays = {}
        for i, (p, v) in enumerate(jax.tree_util.tree_flatten_with_path(tree)[0]):
            a, key = np.asarray(v), f"{i:05d}|{jax.tree_util.keystr(p)}"
            if a.dtype.name == "bfloat16":
                a, key = a.view(np.uint16), key + "|bfloat16"
            arrays[key] = a
        path = os.path.join(self.outdir, "decode_cache.npz")
        tmp = path + f".tmp{os.getpid()}"
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, path)
        return path

    def load_cache(self, path: str, like):
        """Load a file written by save_cache into the structure of `like` (e.g. the decode_init result)."""
        import jax
        import ml_dtypes

        with np.load(path, allow_pickle=False) as z:
            keys = sorted(z.files)
            leaves = [z[k].view(ml_dtypes.bfloat16) if k.endswith("|bfloat16") else z[k] for k in keys]
        treedef = jax.tree_util.tree_structure(like)
        if treedef.num_leaves != len(leaves):
            raise ValueError(f"saved {len(leaves)} cache leaves, expected {treedef.num_leaves}")
        return jax.tree_util.tree_unflatten(treedef, leaves)

    def load_final(self, path: str, like):
        """Load a tree saved by save_final into the structure of `like` (e.g. jax.eval_shape of init)."""
        import jax

        with np.load(path, allow_pickle=False) as z:
            keys = sorted(z.files)
            leaves = [z[k] for k in keys]
        treedef = jax.tree_util.tree_structure(like)
        if treedef.num_leaves != len(leaves):
            raise ValueError(f"saved {len(leaves)} leaves, expected {treedef.num_leaves}")
        return jax.tree_util.tree_unflatten(treedef, leaves)

    def log(self, metrics: dict) -> None:
        with self._lock:
            P.send_msg(self.sock, {"op": "log", "t": time.monotonic(), "m": _jsonable(metrics)})
            self.reader.recv()


def _jsonable(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        try:
            out[str(k)] = float(v)
        except (TypeError, ValueError):
            out[str(k)] = str(v)[:200]
    return out
