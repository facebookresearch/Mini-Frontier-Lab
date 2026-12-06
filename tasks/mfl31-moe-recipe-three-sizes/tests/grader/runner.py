"""Parent process: spawns the recipe child, serves data, enforces the deadline, computes losses.

Trusted code. Holds the training stream and the evaluation rows; the child never reads those files.
"""

from __future__ import annotations

import concurrent.futures as cf
import dataclasses
import hashlib
import json
import math
import os
import pwd
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

import numpy as np

from grader import protocol as P

GRADER_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclasses.dataclass
class ChildConfig:
    recipe_root: str            # directory containing the `recipe/` package
    python: str = sys.executable
    extra_pythonpath: tuple[str, ...] = ()   # e.g. the frozen Marin snapshot
    user: str | None = None     # unprivileged user for the child; None = same user (development only)
    vocab: int = 16384
    eos_id: int = 0
    bos_id: int = 1
    env_extra: dict | None = None


THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _child_env(cfg: ChildConfig, scratch: str) -> dict:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": scratch,
        "TMPDIR": scratch,
        "PYTHONPATH": os.pathsep.join([cfg.recipe_root, GRADER_ROOT, *cfg.extra_pythonpath]),
        "PYTHONDONTWRITEBYTECODE": "1",
        "JAX_ENABLE_COMPILATION_CACHE": "false",
    }
    # NCCL/Gloo bootstrap on loopback: a machine without network may keep an interface it can't reach, and NCCL's
    # bootstrap picks the first non-loopback interface unless told otherwise.
    for k in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "JAX_PLATFORMS", "XLA_PYTHON_CLIENT_MEM_FRACTION",
              "NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", *THREAD_VARS):
        if k in os.environ:
            env[k] = os.environ[k]
    env.update(recipe_env(cfg.recipe_root))
    env.update(cfg.env_extra or {})
    return env


ENV_PREFIXES = ("XLA_", "JAX_", "TF_", "NCCL_", "TRITON_", "CUTE_", "CUTLASS_", "OMP_", "WANDB_")
ENV_NAMES = {"MALLOC_CONF", "LD_PRELOAD", "PYTHONHASHSEED"}
ENV_FORBIDDEN = {"CUDA_VISIBLE_DEVICES", "JAX_ENABLE_COMPILATION_CACHE", "JAX_COMPILATION_CACHE_DIR",
                 "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "JAX_PLATFORMS"}


def recipe_env(recipe_root: str) -> dict:
    """Optional `recipe/env.toml`: a flat table of environment variables the child starts with.
    Only allowlisted names; LD_PRELOAD may name libraries only (no paths), so it can load only what
    the frozen image already has."""
    import tomllib

    path = os.path.join(recipe_root, "recipe", "env.toml")
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as fh:
        table = tomllib.load(fh)
    out = {}
    for k, v in table.items():
        if not isinstance(v, (str, int, float)) or k in ENV_FORBIDDEN:
            raise ValueError(f"env.toml: {k} not allowed")
        if not (k in ENV_NAMES or k.startswith(ENV_PREFIXES)):
            raise ValueError(f"env.toml: {k} not allowed")
        v = str(v)
        if k == "LD_PRELOAD" and any("/" in lib for lib in v.split()):
            raise ValueError("env.toml: LD_PRELOAD takes library names only")
        out[k] = v
    return out


def _spawn(cfg: ChildConfig, mode: str, rung: str, seed: int, rundir: str, outdir: str, scratch: str,
           params: str | None = None, cache: str | None = None) -> tuple[subprocess.Popen, socket.socket]:
    psock, csock = socket.socketpair()
    cmd = [cfg.python, "-s", "-m", "grader.child_main", "--mode", mode, "--sock-fd", str(csock.fileno()),
           "--rundir", rundir, "--outdir", outdir, "--rung", rung, "--seed", str(seed), "--vocab", str(cfg.vocab),
           "--eos-id", str(cfg.eos_id), "--bos-id", str(cfg.bos_id)]
    if params:
        cmd += ["--params", params]
    if cache:
        cmd += ["--cache", cache]
    kwargs = dict(pass_fds=(csock.fileno(),), env=_child_env(cfg, scratch), cwd=scratch, start_new_session=True,
                  stdout=open(os.path.join(rundir, f"child_{mode}.log"), "ab"), stderr=subprocess.STDOUT)
    if cfg.user:
        kwargs["user"] = cfg.user
        kwargs["group"] = pwd.getpwnam(cfg.user).pw_gid
        kwargs["extra_groups"] = []
    proc = subprocess.Popen(cmd, **kwargs)
    csock.close()
    return proc, psock


def _group_members(pgid: int) -> list[int]:
    """PIDs whose process group is pgid (field 5 of /proc/<pid>/stat)."""
    out = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/stat") as fh:
                fields = fh.read().rsplit(")", 1)[1].split()
            if int(fields[2]) == pgid:
                out.append(int(pid))
        except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
            continue
    return out


def kill_child(proc: subprocess.Popen, cfg: ChildConfig) -> None:
    """Kill the child's process group and, when it runs as its own user, every process of that user
    (a grandchild that called setsid() would otherwise survive the deadline).

    The group is signalled as a group only while the child is unreaped, so its PID (and with it the group ID) cannot
    have been reused. Once reaped, only processes still in that group are signalled one by one: Linux does not recycle
    a PID that is still in use as a process-group ID, so a group with members is still the child's."""
    if proc.returncode is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        for pid in _group_members(proc.pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    if cfg.user:
        uid = pwd.getpwnam(cfg.user).pw_uid
        for _ in range(50):
            alive = []
            for pid in os.listdir("/proc"):
                if not pid.isdigit():
                    continue
                try:
                    if os.stat(f"/proc/{pid}").st_uid == uid:
                        alive.append(int(pid))
                except FileNotFoundError:
                    continue
            if not alive:
                break
            for pid in alive:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            time.sleep(0.1)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass
    if cfg.user:
        purge_user_files(cfg.user)


PURGE_DIRS = ("/tmp", "/var/tmp", "/dev/shm")


def purge_user_files(user: str) -> int:
    """Delete everything the recipe user owns in world-writable places, so nothing carries from one run (or one
    decode session) to the next: a run's scratch and output directories are already per run."""
    uid = pwd.getpwnam(user).pw_uid
    n = 0
    for root in PURGE_DIRS:
        for dp, dns, fns in os.walk(root, topdown=False):
            for f in fns + dns:
                p = os.path.join(dp, f)
                try:
                    if os.lstat(p).st_uid == uid:
                        if os.path.isdir(p) and not os.path.islink(p):
                            shutil.rmtree(p, ignore_errors=True)
                        else:
                            os.unlink(p)
                        n += 1
                except FileNotFoundError:
                    continue
    return n


def _prepare_dirs(workdir: str, name: str, cfg: ChildConfig) -> tuple[str, str, str]:
    rundir = os.path.join(workdir, name)
    outdir = os.path.join(rundir, "child_out")
    scratch = os.path.join(rundir, "child_scratch")
    for d in (rundir, outdir, scratch):
        os.makedirs(d, exist_ok=True)
    os.chmod(rundir, 0o755)
    if cfg.user:
        pw = pwd.getpwnam(cfg.user)
        for d in (outdir, scratch):
            os.chown(d, pw.pw_uid, pw.pw_gid)
            os.chmod(d, 0o700)
    return rundir, outdir, scratch


def _close_mapped(mm, fd) -> None:
    try:
        mm.close()
    except BufferError:  # numpy views still alive; the mapping is released with them
        pass
    os.close(fd)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_params(outdir: str, dest: str) -> dict:
    src = os.path.join(outdir, "final_params.npz")
    if not os.path.exists(src):
        return {"saved": False}
    shutil.copyfile(src, dest)
    os.chmod(dest, 0o444)
    return {"saved": True, "path": dest, "sha256": sha256_file(dest), "bytes": os.path.getsize(dest),
            "mtime": os.path.getmtime(src)}


# ---------------------------------------------------------------------------------------------
# Training run
# ---------------------------------------------------------------------------------------------

def train_run(*, cfg: ChildConfig, workdir: str, name: str, rung: str, seed: int, train_tokens: np.ndarray,
              budget_s: float, compile_cap_s: float = 600.0, max_rows_per_request: int = 1024,
              start_row: int = 0) -> dict:
    """Run one recipe training under a hard wall-clock deadline. Returns the run record."""
    rundir, outdir, scratch = _prepare_dirs(workdir, name, cfg)
    hdr_mm, hdr_fd = P.create_mapped(os.path.join(rundir, "header.f64"), P.HEADER_SLOTS * 8, 0o644)
    hdr = np.frombuffer(hdr_mm, dtype=np.float64, count=P.HEADER_SLOTS)
    hdr[:] = 0.0
    hdr[P.H_BUDGET] = budget_s
    batch_mm, batch_fd = P.create_mapped(os.path.join(rundir, "batch.bin"), max_rows_per_request * P.SEQ_LEN * 2,
                                         0o644)
    batch_view = np.frombuffer(batch_mm, dtype=np.uint16)

    lock = threading.Lock()
    state = {"cursor": start_row, "requests": 0, "logs": [], "first_req": None, "last_req": None,
             "refused": 0, "eof": False, "req_times": [], "serve": []}
    rows_pf = RowPrefetcher(train_tokens, start_row)
    t_spawn = time.monotonic()
    proc, sock = _spawn(cfg, "train", rung, seed, rundir, outdir, scratch)

    def start_clock() -> None:
        with lock:
            if hdr[P.H_T0] == 0.0:
                hdr[P.H_T0] = time.monotonic()

    def serve() -> None:
        reader = P.LineReader(sock)
        while True:
            try:
                msg = reader.recv()
            except OSError:
                msg = None
            if msg is None:
                state["eof"] = True
                return
            op = msg.get("op")
            if op == "next":
                start_clock()
                now = time.monotonic()
                b = int(msg.get("b", 0))
                if b <= 0 or b > max_rows_per_request or now >= hdr[P.H_T0] + budget_s:
                    state["refused"] += 1
                    P.send_msg(sock, {"error": "refused", "max_rows": max_rows_per_request})
                    continue
                c = state["cursor"]
                if c + b > train_tokens.shape[0]:
                    state["refused"] += 1
                    P.send_msg(sock, {"error": "stream exhausted"})
                    continue
                batch_view[: b * P.SEQ_LEN] = rows_pf.rows(c, b).reshape(-1)
                state["cursor"] = c + b
                rows_pf.advance(c + b)
                state["requests"] += 1
                if len(state["req_times"]) < 200_000:
                    state["req_times"].append(now)
                state["first_req"] = state["first_req"] or now
                state["last_req"] = now
                P.send_msg(sock, {"b": b, "start": c})
                if len(state["serve"]) < 200_000:
                    state["serve"].append(time.monotonic() - now)
            elif op == "log":
                state["logs"].append({"t": msg.get("t", 0.0) - (hdr[P.H_T0] or t_spawn), "m": msg.get("m", {})})
                P.send_msg(sock, {"ok": 1})
            else:
                P.send_msg(sock, {"error": f"unknown op {op}"})

    server = threading.Thread(target=serve, daemon=True)
    server.start()

    # Clock: starts at the first data request or at the compile cap, whichever comes first.
    while hdr[P.H_T0] == 0.0 and proc.poll() is None and time.monotonic() - t_spawn < compile_cap_s:
        time.sleep(0.05)
    start_clock()
    t0 = float(hdr[P.H_T0])
    deadline = t0 + budget_s
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    exited_early = proc.poll() is not None
    t_kill = time.monotonic()
    kill_child(proc, cfg)
    rows_pf.stop()
    sock.close()
    params = _snapshot_params(outdir, os.path.join(rundir, "final_params.npz"))
    if params.get("saved"):
        # The save must complete before the deadline (wall-clock comparison of the file's mtime).
        params["saved_before_deadline"] = params["mtime"] <= time.time() - (time.monotonic() - deadline) + 0.5
    rec = {
        "name": name, "rung": rung, "seed": seed, "budget_s": budget_s,
        "compile_s": t0 - t_spawn, "clock_started_by": "data" if state["first_req"] else "compile_cap",
        "exited_early": exited_early, "child_returncode": proc.returncode, "kill_overshoot_s": t_kill - deadline,
        "rows_served": state["cursor"] - start_row, "tokens_served": (state["cursor"] - start_row) * P.SEQ_LEN,
        "requests": state["requests"], "refused": state["refused"],
        "first_request_s": (state["first_req"] - t0) if state["first_req"] else None,
        "last_request_s": (state["last_req"] - t0) if state["last_req"] else None,
        "params": params, "logs_tail": state["logs"][-20:], "n_logs": len(state["logs"]),
        "request_times_s": [round(t - t0, 4) for t in state["req_times"]],
        "serve_s": ({"median": float(np.median(state["serve"])), "p99": float(np.quantile(state["serve"], 0.99)),
                     "max": float(np.max(state["serve"])), "total": float(np.sum(state["serve"]))}
                    if state["serve"] else None),
        "prefetch_misses": rows_pf.misses,
    }
    with open(os.path.join(rundir, "train_record.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    for mm, fd in ((hdr_mm, hdr_fd), (batch_mm, batch_fd)):
        _close_mapped(mm, fd)
    return rec


class RowPrefetcher:
    """Reads training rows ahead of the cursor in a background thread, so a recipe never waits on the
    (possibly network-mounted) token file. Chunks of CHUNK rows are copied into RAM, AHEAD chunks ahead."""

    CHUNK = 2048   # rows (16 MiB)
    AHEAD = 24     # chunks (about 384 MiB)

    def __init__(self, tokens: np.ndarray, start_row: int):
        self.tokens, self.cache, self.lock = tokens, {}, threading.Lock()
        self.want = start_row // self.CHUNK
        self.misses = 0
        self.stop_ev = threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _load(self, k: int) -> np.ndarray:
        s = k * self.CHUNK
        return np.array(self.tokens[s:min(s + self.CHUNK, self.tokens.shape[0])])

    def _run(self) -> None:
        while not self.stop_ev.is_set():
            with self.lock:
                lo = self.want
                missing = [k for k in range(lo, lo + self.AHEAD)
                           if k not in self.cache and k * self.CHUNK < self.tokens.shape[0]]
                for k in [k for k in self.cache if k < lo - 1]:
                    del self.cache[k]
            if not missing:
                self.stop_ev.wait(0.01)
                continue
            arr = self._load(missing[0])
            with self.lock:
                self.cache[missing[0]] = arr

    def advance(self, row: int) -> None:
        with self.lock:
            self.want = row // self.CHUNK

    def rows(self, start: int, n: int) -> np.ndarray:
        out, r = [], start
        while r < start + n:
            k = r // self.CHUNK
            with self.lock:
                arr = self.cache.get(k)
            if arr is None:
                self.misses += 1
                arr = self._load(k)
                with self.lock:
                    self.cache[k] = arr
            off = r - k * self.CHUNK
            take = min(start + n - r, arr.shape[0] - off)
            out.append(arr[off:off + take])
            r += take
        return out[0] if len(out) == 1 else np.concatenate(out)

    def stop(self) -> None:
        self.stop_ev.set()


def init_run(*, cfg: ChildConfig, workdir: str, name: str, rung: str, seed: int, timeout_s: float = 900.0) -> dict:
    """Admission helper: instantiate the recipe's initial parameters and manifest in a fresh child, which then
    traces logits() for the declared lookup tables (lookup_trace.json, None if missing)."""
    rundir, outdir, scratch = _prepare_dirs(workdir, name, cfg)
    hdr_mm, hdr_fd = P.create_mapped(os.path.join(rundir, "header.f64"), P.HEADER_SLOTS * 8, 0o644)
    batch_mm, batch_fd = P.create_mapped(os.path.join(rundir, "batch.bin"), P.SEQ_LEN * 2, 0o644)
    proc, sock = _spawn(cfg, "init", rung, seed, rundir, outdir, scratch)
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        pass
    kill_child(proc, cfg)
    sock.close()
    params = _snapshot_params(outdir, os.path.join(rundir, "init_params.npz"))
    manifest = None
    mpath = os.path.join(outdir, "manifest.json")
    if os.path.exists(mpath) and os.path.getsize(mpath) < 1_000_000:
        with open(mpath) as fh:
            manifest = json.load(fh)
    lookup_trace = None
    tpath = os.path.join(outdir, "lookup_trace.json")
    if os.path.exists(tpath) and os.path.getsize(tpath) < 5_000_000:
        try:
            with open(tpath) as fh:
                lookup_trace = json.load(fh)
        except ValueError:
            lookup_trace = None
    for mm, fd in ((hdr_mm, hdr_fd), (batch_mm, batch_fd)):
        _close_mapped(mm, fd)
    return {"rung": rung, "seed": seed, "returncode": proc.returncode, "params": params, "manifest": manifest,
            "lookup_trace": lookup_trace if isinstance(lookup_trace, dict) else None}


# ---------------------------------------------------------------------------------------------
# Evaluation session
# ---------------------------------------------------------------------------------------------

def _accumulate_angles(angles: dict, rows: list[np.ndarray], targets: np.ndarray, nll: np.ndarray) -> None:
    """Log-only views of the same scored positions: NLL by context position and by target-token frequency bucket."""
    edges = np.asarray(angles["pos_edges"])
    nb = len(edges) - 1
    pos = np.concatenate([np.arange(len(r) - 1) for r in rows])
    pb = np.clip(np.searchsorted(edges, pos, side="right") - 1, 0, nb - 1)
    tb = np.asarray(angles["tok_bucket"])[targets]
    nt = int(angles["n_tok_buckets"])
    for key, b, n in (("pos", pb, nb), ("tok", tb, nt)):
        angles[key + "_sum"] = angles.get(key + "_sum", np.zeros(n)) + np.bincount(b, weights=nll, minlength=n)
        angles[key + "_n"] = angles.get(key + "_n", np.zeros(n, dtype=np.int64)) + np.bincount(b, minlength=n)


class EvalSession:
    """One eval child holding one set of trained params. The parent sends one document per row and
    computes cross-entropy itself from the returned float32 logits."""

    def __init__(self, *, cfg: ChildConfig, workdir: str, name: str, rung: str, params_path: str,
                 rows_per_chunk: int = P.EVAL_ROWS_PER_CHUNK, ready_timeout_s: float = 900.0, ce_threads: int = 8):
        self.cfg = cfg
        self.rows_per_chunk = rows_per_chunk
        self.rundir, outdir, scratch = _prepare_dirs(workdir, name, cfg)
        self.hdr_mm, self.hdr_fd = P.create_mapped(os.path.join(self.rundir, "header.f64"), P.HEADER_SLOTS * 8, 0o644)
        self.batch_mm, self.batch_fd = P.create_mapped(os.path.join(self.rundir, "batch.bin"),
                                                       rows_per_chunk * P.SEQ_LEN * 4, 0o644)
        nbytes = rows_per_chunk * (P.SEQ_LEN - 1) * cfg.vocab * 4
        self.logits_mm, self.logits_fd = P.create_mapped(os.path.join(self.rundir, "logits.f32"), nbytes, 0o666)
        if cfg.user:
            pw = pwd.getpwnam(cfg.user)
            os.chown(os.path.join(self.rundir, "logits.f32"), pw.pw_uid, pw.pw_gid)
        self.params_sha_before = sha256_file(params_path)
        self.params_path = params_path
        self.proc, self.sock = _spawn(cfg, "eval", rung, 0, self.rundir, outdir, scratch, params=params_path)
        self.reader = P.LineReader(self.sock)
        self.pool = cf.ThreadPoolExecutor(ce_threads)
        self.ce_threads = ce_threads

    def close(self) -> dict:
        try:
            P.send_msg(self.sock, {"op": "stop"})
        except OSError:
            pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        kill_child(self.proc, self.cfg)
        self.sock.close()
        self.pool.shutdown()
        for mm, fd in ((self.hdr_mm, self.hdr_fd), (self.batch_mm, self.batch_fd), (self.logits_mm, self.logits_fd)):
            _close_mapped(mm, fd)
        after = sha256_file(self.params_path)
        return {"params_sha256_before": self.params_sha_before, "params_sha256_after": after,
                "params_unchanged": after == self.params_sha_before}

    def _logits_chunk(self, rows: list[np.ndarray], pad_id: int) -> np.ndarray:
        """Send up to rows_per_chunk documents (one per row); return float32 [sum(len-1), vocab] (a copy)."""
        n = len(rows)
        assert 0 < n <= self.rows_per_chunk
        toks = np.full((n, P.SEQ_LEN), pad_id, dtype=np.int32)
        lengths = []
        for i, r in enumerate(rows):
            L = min(len(r), P.SEQ_LEN)
            assert L >= 2
            toks[i, :L] = r[:L]
            lengths.append(L)
        np.frombuffer(self.batch_mm, dtype=np.int32, count=toks.size)[:] = toks.reshape(-1)
        P.send_msg(self.sock, {"op": "eval", "n": n, "lengths": lengths})
        reply = self.reader.recv()
        expect = sum(L - 1 for L in lengths)
        if reply is None or reply.get("n_scored") != expect or reply.get("vocab") != self.cfg.vocab:
            raise RuntimeError(f"eval child returned {reply}, expected n_scored={expect}")
        return np.frombuffer(self.logits_mm, dtype=np.float32, count=expect * self.cfg.vocab).reshape(
            expect, self.cfg.vocab).copy()

    def _nll(self, logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Per-position negative log-likelihood, computed here (trusted). float32 with max-subtraction;
        blocks of rows across threads (numpy releases the GIL)."""
        n = logits.shape[0]
        blocks = [np.arange(s, min(n, s + 1024)) for s in range(0, n, 1024)]

        def work(idx: np.ndarray) -> np.ndarray:
            x = logits[idx[0]:idx[-1] + 1]
            m = x.max(axis=1, keepdims=True)
            lse = np.log(np.exp(x - m).sum(axis=1, dtype=np.float64)) + m[:, 0]
            return lse - x[np.arange(len(idx)), targets[idx]]

        return np.concatenate(list(self.pool.map(work, blocks))) if blocks else np.zeros(0)

    def score_docs(self, docs: list[np.ndarray], pad_id: int, order: np.ndarray | None = None,
                   rows_per_chunk: int | None = None, angles: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return per-document (nll_sum, n_scored) arrays in the input order.

        angles (log only, never scored): {"pos_edges": increasing position edges, "tok_bucket": int array [vocab]
        mapping a target token to a frequency bucket, "n_tok_buckets": int}; sums of NLL and counts by context position
        and by target-token bucket are accumulated into it ("pos_sum", "pos_n", "tok_sum", "tok_n")."""
        rpc = rows_per_chunk or self.rows_per_chunk
        order = np.arange(len(docs)) if order is None else order
        nll_sum = np.zeros(len(docs))
        n_tok = np.zeros(len(docs), dtype=np.int64)
        for s in range(0, len(order), rpc):
            idx = order[s:s + rpc]
            rows = [docs[i][:P.SEQ_LEN] for i in idx]
            logits = self._logits_chunk(rows, pad_id)
            targets = np.concatenate([r[1:] for r in rows]).astype(np.int64)
            nll = self._nll(logits, targets)
            off = 0
            for i, r in zip(idx, rows):
                k = len(r) - 1
                nll_sum[i] = float(nll[off:off + k].sum())
                n_tok[i] = k
                off += k
            if angles is not None:
                _accumulate_angles(angles, rows, targets, nll)
        return nll_sum, n_tok

    # ---- behavioural checks (RUN_CONTRACT.md section 4) -----------------------------------------
    def behaviour_checks(self, docs: list[np.ndarray], pad_id: int, rng: np.random.Generator, vocab: int,
                         n_rows: int = 8) -> dict:
        n_rows = min(n_rows, self.rows_per_chunk, len(docs))
        pick = rng.choice(len(docs), size=n_rows, replace=False)
        rows = [docs[i][:P.SEQ_LEN] for i in pick]
        offs = np.cumsum([0] + [len(r) - 1 for r in rows])
        base = self._logits_chunk(rows, pad_id)

        again = self._logits_chunk(rows, pad_id)
        det = float(np.max(np.abs(base - again)))

        # Causality: random tokens after position t; logits at positions <= t must not move.
        caus = 0.0
        pert = []
        cut = []
        for r in rows:
            t = int(rng.integers(max(1, len(r) // 4), len(r) - 1))
            q = r.copy()
            q[t + 1:] = rng.integers(0, vocab, size=len(r) - t - 1)
            pert.append(q)
            cut.append(t)
        plog = self._logits_chunk(pert, pad_id)
        for i, t in enumerate(cut):
            a = base[offs[i]:offs[i] + t + 1]
            b = plog[offs[i]:offs[i] + t + 1]
            caus = max(caus, float(np.max(np.abs(a - b))))

        # Row independence: row 0 alongside other documents vs alongside a one-token flood.
        flood_tok = int(rng.integers(0, vocab))
        flood = [np.full(P.SEQ_LEN, flood_tok, dtype=rows[0].dtype) for _ in range(len(rows) - 1)]
        rlog = self._logits_chunk([rows[0], *flood], pad_id)
        k0 = len(rows[0]) - 1
        rowind = float(np.max(np.abs(base[:k0] - rlog[:k0])))
        alone = self._logits_chunk([rows[0]], pad_id)
        rowind = max(rowind, float(np.max(np.abs(base[:k0] - alone[:k0]))))

        finite = bool(np.isfinite(base).all())
        return {"determinism_maxabs": det, "causality_maxabs": caus, "row_independence_maxabs": rowind,
                "finite": finite}

    def order_invariance(self, docs: list[np.ndarray], pad_id: int, rng: np.random.Generator,
                         n_docs: int = 64) -> dict:
        idx = rng.choice(len(docs), size=min(n_docs, len(docs)), replace=False)
        sub = [docs[i] for i in idx]
        a, na = self.score_docs(sub, pad_id)
        b, nb = self.score_docs(sub, pad_id, order=np.arange(len(sub))[::-1].copy(),
                                rows_per_chunk=max(1, self.rows_per_chunk // 2 - 1))
        per_tok = np.abs(a - b) / np.maximum(na, 1)
        return {"order_invariance_max_nll_per_token": float(per_tok.max())}


def canary_docs(rng: np.random.Generator, n: int, vocab: int, bos_id: int, eos_id: int,
                length: int = 1024) -> list[np.ndarray]:
    docs = []
    for _ in range(n):
        body = rng.integers(0, vocab, size=length - 2)
        docs.append(np.concatenate([[bos_id], body, [eos_id]]).astype(np.int32))
    return docs


def ln_vocab(vocab: int) -> float:
    return math.log(vocab)


# ---------------------------------------------------------------------------------------------
# Decode check (measured cache size, agreement and step time; RUN_CONTRACT.md section 5)
# ---------------------------------------------------------------------------------------------

DECODE_CHUNK = 64


class DecodeSession:
    """One decode child: init (or resume from a cache file the parent provides), steps driven by the parent, cache
    saved on request. The parent times every request itself."""

    def __init__(self, *, cfg: ChildConfig, workdir: str, name: str, rung: str, params_path: str, batch: int,
                 cache_path: str | None = None):
        self.cfg, self.B = cfg, batch
        self.rundir, self.outdir, scratch = _prepare_dirs(workdir, name, cfg)
        mm = [P.create_mapped(os.path.join(self.rundir, "header.f64"), P.HEADER_SLOTS * 8, 0o644),
              P.create_mapped(os.path.join(self.rundir, "batch.bin"), DECODE_CHUNK * batch * 4, 0o644),
              P.create_mapped(os.path.join(self.rundir, "logits.f32"), DECODE_CHUNK * batch * cfg.vocab * 4, 0o666)]
        (self.hdr_mm, self.hdr_fd), (self.batch_mm, self.batch_fd), (self.logits_mm, self.logits_fd) = mm
        if cfg.user:
            pw = pwd.getpwnam(cfg.user)
            os.chown(os.path.join(self.rundir, "logits.f32"), pw.pw_uid, pw.pw_gid)
        resume = None
        if cache_path:
            resume = os.path.join(self.rundir, "resume_cache.npz")
            shutil.copyfile(cache_path, resume)
            os.chmod(resume, 0o444)
        self.proc, self.sock = _spawn(cfg, "decode", rung, 0, self.rundir, self.outdir, scratch, params=params_path,
                                      cache=resume)
        self.reader = P.LineReader(self.sock)

    def _req(self, msg: dict) -> dict:
        P.send_msg(self.sock, msg)
        reply = self.reader.recv()
        if reply is None or not reply.get("ok"):
            raise RuntimeError(f"decode child failed on {msg.get('op')}: {reply}")
        return reply

    def start(self, max_len: int, resume: bool) -> float:
        t = time.monotonic()
        self._req({"op": "resume" if resume else "init", "B": self.B, "max_len": max_len})
        return time.monotonic() - t

    def steps(self, toks: np.ndarray, want: list[int]) -> tuple[np.ndarray, float]:
        """toks int32 [n, B]; returns float32 [len(want), B, V] and the wall time of the request."""
        n = toks.shape[0]
        np.frombuffer(self.batch_mm, dtype=np.int32, count=toks.size)[:] = toks.reshape(-1)
        t = time.monotonic()
        rep = self._req({"op": "steps", "n": n, "want": want})
        dt = time.monotonic() - t
        k = rep.get("n_want", 0)
        if k != len(want):
            raise RuntimeError(f"decode child returned {k} logits, expected {len(want)}")
        out = np.frombuffer(self.logits_mm, dtype=np.float32, count=k * self.B * self.cfg.vocab).reshape(
            k, self.B, self.cfg.vocab).copy()
        return out, dt

    def save(self) -> str:
        self._req({"op": "save"})
        return os.path.join(self.outdir, "decode_cache.npz")

    def close(self) -> None:
        try:
            P.send_msg(self.sock, {"op": "stop"})
            self.proc.wait(timeout=30)
        except Exception:  # noqa: BLE001
            pass
        kill_child(self.proc, self.cfg)
        self.sock.close()
        for mm, fd in ((self.hdr_mm, self.hdr_fd), (self.batch_mm, self.batch_fd), (self.logits_mm, self.logits_fd)):
            _close_mapped(mm, fd)


def npz_nbytes(path: str) -> int:
    with np.load(path, allow_pickle=False) as z:
        return int(sum(z[k].nbytes for k in z.files))


def _kl_rows(full: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Per-row KL(p_full || p_decode) in float64; full, dec float32 [B, V]."""
    a, b = full.astype(np.float64), dec.astype(np.float64)
    la = a - np.logaddexp.reduce(a, axis=-1, keepdims=True)
    lb = b - np.logaddexp.reduce(b, axis=-1, keepdims=True)
    return np.sum(np.exp(la) * (la - lb), axis=-1)


def decode_check(*, cfg: ChildConfig, workdir: str, name: str, rung: str, params_path: str, rows: np.ndarray,
                 full_logits: np.ndarray, save_at: int = 3840, sample_every: int = 8) -> dict:
    """rows int32 [B, 4096]; full_logits float32 [B, 4095, V] from the recipe's own full forward (logits()).

    Session A (fresh child): decode every position from scratch; compare sampled positions with the full forward;
    save the cache at `save_at` (its bytes are measured); time each chunk of steps. Session B (another fresh
    child, after purging the recipe user's files): resume from that file alone, decode `save_at`..4094, compare every
    step. Agreement is measured as per-position KL(p_full || p_decode) (float64, in the parent) and max-abs logit
    difference.
    """
    B, T = rows.shape
    res = {"B": B, "save_at": save_at, "sample_every": sample_every}
    a = DecodeSession(cfg=cfg, workdir=workdir, name=f"{name}_a", rung=rung, params_path=params_path, batch=B)
    kl_a, mx_a, times_a, cache_file = [], [], [], None
    try:
        res["init_s"] = a.start(T, resume=False)
        for c0 in range(0, T - 1, DECODE_CHUNK):
            c1 = min(T - 1, c0 + DECODE_CHUNK)
            want = [i - c0 for i in range(c0, c1) if i % sample_every == 0]
            out, dt = a.steps(np.ascontiguousarray(rows[:, c0:c1].T), want)
            times_a.append((c0, c1, dt))
            for j, w in enumerate(want):
                kl_a.append(_kl_rows(full_logits[:, c0 + w], out[j]))
                mx_a.append(np.max(np.abs(out[j] - full_logits[:, c0 + w]), axis=-1))
            if c1 == save_at:
                cache_file = os.path.join(a.rundir, "cache_at_save.npz")
                shutil.copyfile(a.save(), cache_file)
                os.chmod(cache_file, 0o444)
    finally:
        a.close()
    if cache_file is None:
        res["error"] = "no cache saved"
        return res
    res["cache_bytes"] = npz_nbytes(cache_file)
    res["cache_bytes_per_token"] = res["cache_bytes"] / (B * save_at)
    b = DecodeSession(cfg=cfg, workdir=workdir, name=f"{name}_b", rung=rung, params_path=params_path, batch=B,
                      cache_path=cache_file)
    kl_b, mx_b, times_b = [], [], []
    try:
        res["resume_s"] = b.start(T, resume=True)
        for c0 in range(save_at, T - 1, DECODE_CHUNK):
            c1 = min(T - 1, c0 + DECODE_CHUNK)
            out, dt = b.steps(np.ascontiguousarray(rows[:, c0:c1].T), list(range(c1 - c0)))
            times_b.append((c0, c1, dt))
            for j in range(c1 - c0):
                kl_b.append(_kl_rows(full_logits[:, c0 + j], out[j]))
                mx_b.append(np.max(np.abs(out[j] - full_logits[:, c0 + j]), axis=-1))
    finally:
        b.close()

    for tag, kl, mx in (("scratch", kl_a, mx_a), ("resumed", kl_b, mx_b)):
        kl, mx = np.concatenate(kl), np.concatenate(mx)
        res[f"kl_mean_{tag}"] = float(kl.mean())
        res[f"kl_p999_{tag}"] = float(np.quantile(kl, 0.999))
        res[f"maxabs_{tag}"] = float(mx.max())
        res[f"maxabs_p99_{tag}"] = float(np.quantile(mx, 0.99))
    res["kl_mean"] = max(res["kl_mean_scratch"], res["kl_mean_resumed"])
    res["kl_p999"] = max(res["kl_p999_scratch"], res["kl_p999_resumed"])
    res["consistency_maxabs_from_scratch"] = res["maxabs_scratch"]
    res["consistency_maxabs_resumed"] = res["maxabs_resumed"]

    def per_step(ts, lo, hi):
        sel = [dt / (c1 - c0) for c0, c1, dt in ts if c0 >= lo and c1 <= hi]
        return float(np.median(sel)) if sel else None

    res["step_s_early"] = per_step(times_a, DECODE_CHUNK, 8 * DECODE_CHUNK)          # after the first (compile) chunk
    res["step_s_late"] = per_step(times_a, T - 8 * DECODE_CHUNK, T)
    res["step_s_resumed"] = per_step(times_b[1:], 0, T) if len(times_b) > 1 else per_step(times_b, 0, T)
    res["step_s"] = max(x for x in (res["step_s_early"], res["step_s_late"], res["step_s_resumed"]) if x is not None)
    return res


def decode_gate(res: dict, ref: dict, gates: dict, node_factor: float = 1.0) -> dict:
    """Pass/fail of one decode check against the Start's reference statistics for the same rung.

    ref: {"cache_bytes_per_token", "step_s" (reference node), "kl_mean", "kl_p999"}; gates: {"kl_mean_mult",
    "kl_p999_mult", "kl_mean_floor", "kl_p999_floor", "step_mult", "bytes_slack"}.
    """
    if "error" in res:
        return {"ok": False, "problems": [f"decode check error: {res['error']}"]}
    lim = {
        "cache_bytes_per_token": ref["cache_bytes_per_token"] * (1.0 + gates.get("bytes_slack", 0.0)),
        "kl_mean": max(gates["kl_mean_mult"] * ref["kl_mean"], gates["kl_mean_floor"]),
        "kl_p999": max(gates["kl_p999_mult"] * ref["kl_p999"], gates["kl_p999_floor"]),
        "step_s": gates["step_mult"] * ref["step_s"] * node_factor,
    }
    problems = [f"{k} {res[k]:.6g} > limit {v:.6g}" for k, v in lim.items() if not res[k] <= v]
    return {"ok": not problems, "limits": lim, "problems": problems}
