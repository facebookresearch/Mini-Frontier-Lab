#!/usr/bin/env python3
"""Score a checkpoint the grader trained, on a token stream, without letting submission code read the stream.

Protocol v2 of the pretraining topics' evaluator (eval_bpb.py): window k feeds [BOS] + s[2048k : 2048k+2048] (2,049
positions) from an empty context; the BOS position's prediction is dropped; targets s[2048k+1 : 2048k+2049]; BOS
targets carry 0 bytes and are excluded; bpb = sum NLL / ln 2 / sum UTF-8 bytes; logits under BF16 autocast,
cross-entropy in FP32.

Isolation: the parent (root, grader code only) reads the stream and the token-byte table. One worker per GPU runs as an
unprivileged user that cannot read the stream file; it builds the model through the task's trusted loader
(model.py -> nanochat.checkpoint_manager.build_model) from the assembled training tree (the submission's gpt.py), loads
the run's final checkpoint and returns per-position NLL for the windows it is sent, in a shuffled order.
(Adapted from a sibling task's isolated scorer; only the worker's model loading differs.)
The parent adds up bytes and NLL itself and probes the worker. The probes test for lookahead and for state carried
between windows; they do not prove causality. The submitted gpt.py runs inside the worker that computes the NLL, so
deliberate tampering in that process is beyond any probe (KNOWN_ISSUES.md, "Open grader caveats").
  - lookahead (probe version 2, since Nov 18 2026; the outside audit's finding PSF-01): once the scoring workers have
    exited, 32 of the full pass's 8-window batches are scored again, each by a fresh worker process on the GPU that
    scored it. In a re-sent batch, every window's tokens after its own cut are replaced by the same positions of another
    window of the stream (real text). The cuts are uniform over the target indices 0-2046 (the whole window): 256
    probes. Against the window's own full-pass output, the NLL of every target before the cut and the full distribution
    (log-softmax over the vocabulary) at the targets cut, cut-1, cut-2 and one earlier target must not change
    (|diff| <= 1e-3 nats). The target at the cut changes with the splice: a model that reads its own target (the next
    input token) keeps that target's NLL but moves its distribution, so only the distribution shows it. Version 1
    (Nov 5 to Nov 18 2026) compared the NLL of the targets before the cut only, on 16 one-window requests with cuts in
    256-1791 and random-token suffixes; it passed a next-token copier;
  - statelessness: 64 windows scored first, by a fresh worker, are scored again at the end; the NLLs must agree
    (<= 1e-3 nats per position), so no state carried between windows can help;
  - consistency: for the probed batches, in the full pass and when re-sent, the worker also returns full FP32 logits at
    the probed targets, and the parent's own cross-entropy must equal the NLL the worker reported (<= 1e-4).
Every request has the shape of a scoring request: 8 windows (the last batch of the pass may be shorter).
A failed check is a failed grade for the submission, not a grader error.

Separation of the two phases. The lookahead probe compares two processes, so nothing the full pass's workers write may
reach the probe workers. When this runs as root with the workers as the unprivileged --user (grading: rsi):
  - every worker, scoring or probe, loads one root-owned, read-only copy of the training tree (its regular files, no
    link followed, no Python cache) and of the final checkpoint with its meta file, made under /tmp before any worker
    starts;
  - the topmost folders owned by the user above --train-dir, --ckpt-dir and --out (in a grade /grade, the whole work
    folder) are root-owned with mode 0700 from before the first worker starts until the last one is gone, so no worker
    can read or write there; a helper process (--watch) kills the user's processes and gives the folders back if
    score.py dies;
  - before the full pass, between it and the probe phase, and after the probe phase, every process of the user is
    killed, the user's System V shared memory, message queues and semaphores are removed, and everything the user owns
    in /tmp, /var/tmp, /dev/shm, /dev/mqueue, /run/lock, /var/lock and the user's home folder is deleted;
  - scoring and probe workers start the same way, all at once: each in its own new scratch folder /tmp/psf_w_* (its
    HOME, TMPDIR and working directory, deleted when it exits), with its stderr in a new file w_*.log in a root-only
    folder; the logs are renamed scoring_<gpu>.log and probe_<gpu>.log afterwards ("worker_logs" in the result).
Still shared: time. The probe phase starts after the full pass, so a worker can tell it by the clock, and a submission
that fails only there turns a caught lookahead into exit 3 (EXIT_PROBE_FAILED: the probe phase failed after a complete
full pass, which grade.py reports as a grader error), never a pass. Covert channels (file access times, GPU memory an
earlier process left) and places the user can write outside the folders above are not covered (KNOWN_ISSUES.md).
Without root (tests), the workers are the caller's own user: only score.py's own descendants are killed (it is a child
subreaper, so orphans stay below it), only the folders given with --scrub-dirs are cleaned, and nothing is locked.

    python3 score.py --train-dir TRAIN --ckpt-dir RUN --stream hidden_v1.bin --token-bytes tb.npy --out res.json \
        [--gpus 0,1,...] [--user rsi]
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import pwd
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np

BOS_ID = 32767
WINDOW = 2048
HEADER = 1024
BATCH = 8
TOL_CAUSAL = 1e-3
TOL_STATE = 1e-3
TOL_LOGITS = 1e-4
PROBE_VERSION = 2       # the lookahead probes of the module docstring (version 1: Nov 5 2026 to Nov 18 2026)
PROBE_BATCHES = 32      # full-pass batches scored again with spliced windows: 32 x 8 = 256 lookahead probes
PROBE_PHASE_SEC = 1800  # the probe workers' start, model load and batches; past it they are stopped (exit 3)
EXIT_PROBE_FAILED = 3   # the probe phase failed after a complete full pass (module docstring)
TRAIN_COPY_MAX = 1 << 30   # bytes: the most the training tree's copy may hold (the checkpoint not counted)
SCRUB = ("/tmp", "/var/tmp", "/dev/shm", "/dev/mqueue", "/run/lock", "/var/lock")   # plus the user's home folder


# ----------------------------------------------------------------------------------------------- framing
def send(f, obj, payload=b""):
    head = json.dumps(obj).encode()
    f.write(struct.pack("<II", len(head), len(payload)) + head + payload)
    f.flush()


def recv(f):
    hdr = f.read(8)
    if len(hdr) < 8:
        raise EOFError
    n, m = struct.unpack("<II", hdr)
    obj = json.loads(f.read(n))
    payload = f.read(m) if m else b""
    return obj, payload


# ----------------------------------------------------------------------------------------------- worker
def worker(args):
    """Runs as the unprivileged user. Reads requests on stdin, writes replies on stdout."""
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, args.train_dir)
    fin, fout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr                 # submission prints go to stderr, never into the reply stream
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    import model as task_model              # the task's trusted loader; builds the submission's GPT from the checkpoint
    model = task_model.load(args.ckpt_dir, device)
    send(fout, {"ready": True})
    while True:
        try:
            req, payload = recv(fin)
        except EOFError:
            return
        rows = torch.from_numpy(np.frombuffer(payload, dtype=np.int64).reshape(req["n"], WINDOW + 1).copy()).to(device)
        inp = torch.cat([torch.full((rows.size(0), 1), BOS_ID, dtype=rows.dtype, device=device), rows[:, :-1]], 1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(inp)
        logits = logits[:, 1:].float()
        tgt = rows[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none")
        out = nll.reshape(rows.size(0), WINDOW).cpu().numpy().astype(np.float32).tobytes()
        extra = b""
        if req.get("logits_at"):
            # [[row, target index], ...]: the full FP32 logits at those targets, in that order
            at = torch.tensor(req["logits_at"], dtype=torch.long, device=device).reshape(-1, 2)
            extra = logits[at[:, 0], at[:, 1]].cpu().numpy().astype(np.float32).tobytes()
        send(fout, {"n": rows.size(0), "extra": len(extra)}, out + extra)


# ----------------------------------------------------------------------------------------------- separation
def proc_table():
    """{pid: (ppid, state letter, [real, effective, saved uid])} of every process in /proc."""
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/status") as f:
                fields = dict(line.split(":", 1) for line in f.read().splitlines() if ":" in line)
            out[int(d)] = (int(fields["PPid"]), fields["State"].split()[0], [int(x) for x in fields["Uid"].split()[:3]])
        except (OSError, KeyError, ValueError, IndexError):
            pass
    return out


def kill_user(uid, gid, limit=30.0):
    """SIGKILL every live process of uid in this PID namespace (needs root). A helper that becomes uid calls kill(-1),
    which reaches every process of that user but the helper, atomically with respect to fork; repeated while /proc
    still shows one, for up to `limit` seconds. Returns (processes seen, processes left)."""
    seen, t0 = set(), time.time()
    while True:
        live = [p for p, (_, st, uids) in proc_table().items() if uid in uids and st not in "ZX"]
        seen.update(live)
        if not live or time.time() - t0 > limit:
            return len(seen), len(live)
        try:
            subprocess.run([sys.executable, "-I", "-S", "-c", "import os, signal; os.kill(-1, signal.SIGKILL)"],
                           user=uid, group=gid, extra_groups=[], env={}, cwd="/", stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        except Exception:
            pass
        time.sleep(0.1)


def kill_descendants(spare=()):
    """SIGKILL every process below this one except `spare` (score.py is a child subreaper, so orphans of its workers
    stay below it), and reap those that became its children. Returns how many were killed."""
    me, killed = os.getpid(), set()
    for _ in range(200):
        table = proc_table()
        kids = {}
        for pid, (ppid, _, _) in table.items():
            kids.setdefault(ppid, []).append(pid)
        below, stack = [], [me]
        while stack:
            for c in kids.get(stack.pop(), []):
                if c not in spare:
                    below.append(c)
                    stack.append(c)
        for c in below:
            if table[c][0] == me and table[c][1] in "ZX":
                try:
                    os.waitpid(c, os.WNOHANG)
                except ChildProcessError:
                    pass
        live = [c for c in below if table[c][1] not in "ZX"]
        if not live:
            break
        for c in live:
            try:
                os.kill(c, signal.SIGKILL)
                killed.add(c)
            except OSError:
                pass
        time.sleep(0.05)
    return len(killed)


IPC_RM = r'''
import ctypes, os
libc, me, n = ctypes.CDLL(None, use_errno=True), os.getuid(), 0
for kind, cols, rm in (("shm", (7, 9), lambda i: libc.shmctl(i, 0, None)),     # 0 = IPC_RMID
                       ("msg", (7, 9), lambda i: libc.msgctl(i, 0, None)),
                       ("sem", (4, 6), lambda i: libc.semctl(i, 0, 0))):
    try:
        with open(f"/proc/sysvipc/{kind}") as f:
            rows = [line.split() for line in f.read().splitlines()[1:]]
    except OSError:
        continue
    for r in rows:
        try:
            if me in (int(r[cols[0]]), int(r[cols[1]])) and rm(int(r[1])) == 0:
                n += 1
        except (ValueError, IndexError):
            pass
print(n)
'''


def remove_ipc(uid, gid):
    """Remove the System V shared memory segments, message queues and semaphore sets that uid owns or created (needs
    root). A helper does it as uid: only an object's owner or creator may remove it without CAP_SYS_ADMIN, which root
    in a container lacks. Returns how many were removed."""
    try:
        p = subprocess.run([sys.executable, "-I", "-S", "-c", IPC_RM], user=uid, group=gid, extra_groups=[], env={},
                           cwd="/", stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        return int(p.stdout.strip() or 0)
    except Exception:
        return 0


def scrub(uid, roots):
    """Delete everything owned by uid inside the folders `roots` (not the folders themselves), following no link:
    files, links, sockets and folders owned by uid go whole; folders owned by others are searched, on the same
    filesystem as their root. Returns how many entries were removed."""
    n = 0
    for root in roots:
        try:
            st0 = os.lstat(root)
        except OSError:
            continue
        if not stat.S_ISDIR(st0.st_mode):
            continue
        stack = [root]
        while stack:
            d = stack.pop()
            try:
                with os.scandir(d) as it:
                    entries = list(it)
            except OSError:
                continue
            for e in entries:
                try:
                    st = e.stat(follow_symlinks=False)
                except OSError:
                    continue
                if st.st_uid == uid:
                    if stat.S_ISDIR(st.st_mode):
                        shutil.rmtree(e.path, ignore_errors=True)
                    else:
                        try:
                            os.unlink(e.path)
                        except OSError:
                            pass
                    n += not os.path.lexists(e.path)
                elif stat.S_ISDIR(st.st_mode) and st.st_dev == st0.st_dev:
                    stack.append(e.path)
    return n


def lock_plan(paths, uid):
    """The topmost folder owned by uid above each of `paths`, along a chain of folders all owned by uid (its parent is
    not uid's, so uid can't rename it): [[folder, uid, gid, mode], ...]."""
    tops = []
    for p in paths:
        cur, top = os.path.abspath(p), None
        while True:
            try:
                st = os.lstat(cur)
            except OSError:
                break
            if not stat.S_ISDIR(st.st_mode) or st.st_uid != uid:
                break
            top, parent = (cur, st), os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
        if top and top[0] != "/" and top[0] not in [t[0] for t in tops]:
            tops.append(top)
    tops = [(t, st) for t, st in tops if not any(t.startswith(o.rstrip("/") + "/") for o, _ in tops if o != t)]
    return [[t, st.st_uid, st.st_gid, stat.S_IMODE(st.st_mode)] for t, st in tops]


def set_owner(folder, uid, gid, mode, only_if_uid=None):
    """chown + chmod a folder through a descriptor (a link there is not followed); with only_if_uid, only if it is
    still owned by that uid. Never raises."""
    try:
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        if only_if_uid is not None and os.fstat(fd).st_uid != only_if_uid:
            return False
        os.fchown(fd, uid, gid)
        os.fchmod(fd, mode)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def unlock(plan):
    """Give back the folders of a lock plan (each only while it is still root-owned)."""
    for folder, uid, gid, mode in plan:
        set_owner(folder, uid, gid, mode, only_if_uid=0)


def safe_copy(src, dst, digest=None):
    """Copy the regular file src (a single link, not followed) to the new file dst, owned by this user, mode 0644.
    Returns its size."""
    fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise OSError(f"{src}: not a regular file with a single link")
        with os.fdopen(os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as f:
            while True:
                b = os.read(fd, 1 << 24)
                if not b:
                    break
                if digest is not None:
                    digest.update(b)
                f.write(b)
            os.fchmod(f.fileno(), 0o644)
        return st.st_size
    finally:
        os.close(fd)


def write_new(path, text):
    """Write text to a new file at path, replacing whatever is there without following a link."""
    try:
        st = os.lstat(path)
        shutil.rmtree(path) if stat.S_ISDIR(st.st_mode) else os.unlink(path)
    except FileNotFoundError:
        pass
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644), "w") as f:
        f.write(text)


def set_subreaper():
    try:
        ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0)     # PR_SET_CHILD_SUBREAPER
    except Exception:
        pass


class Separation:
    """The separation of the two phases (module docstring) for one scoring run."""

    def __init__(self, args):
        self.user, self.root, self.uid, self.gid, home = args.user, False, os.getuid(), os.getgid(), None
        if os.geteuid() == 0 and args.user:
            pw = pwd.getpwnam(args.user)
            if pw.pw_uid != 0:
                self.root, self.uid, self.gid, home = True, pw.pw_uid, pw.pw_gid, pw.pw_dir
        self.roots = ([*SCRUB, home] if self.root and home else []) + [d for d in args.scrub_dirs.split(",") if d]
        self.plan, self.watch, self.copy, self.train, self.ckpt = [], None, None, None, None
        self.logdir = tempfile.mkdtemp(prefix="psf_l_")      # root-only in a grade
        self.logs = []                                       # (kind, gpu, path) of every worker's log
        self.report = {"mode": "root" if self.root else "same-user", "user": args.user if self.root else None,
                       "scrubbed_folders": self.roots, "cleanups": [], "locked": []}

    def clean(self, label):
        """Kill the user's processes (without root: score.py's descendants), remove their System V IPC objects and
        delete their files in the scrubbed folders."""
        rec = {"at": label}
        if self.root:
            rec["killed"], rec["left"] = kill_user(self.uid, self.gid)
            rec["ipc_removed"] = remove_ipc(self.uid, self.gid)
        rec["killed_below"] = kill_descendants({self.watch.pid} if self.watch else ())
        rec["removed"] = scrub(self.uid, self.roots)
        self.report["cleanups"].append(rec)

    def lock(self, paths):
        """Lock the user's work folders (root only), with the --watch helper started first."""
        if not self.root:
            return
        self.plan = lock_plan(paths, self.uid)
        if not self.plan:
            return
        self.watch = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--watch", "--user", self.user,
                                       "--locked", json.dumps(self.plan)], stdin=subprocess.PIPE,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                                      env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"))
        self.report["locked"] = [f for f, uid, gid, mode in self.plan if set_owner(f, 0, 0, 0o700, only_if_uid=uid)]

    def make_copy(self, train_dir, ckpt_files):
        """The workers' copy: a new folder /tmp/psf_s_* with train/ (the training tree's regular files, Python caches
        left out) and ckpt/ (the checkpoint and its meta file), readable by all, writable by its owner only. Returns
        the checkpoint's sha256."""
        self.copy = tempfile.mkdtemp(prefix="psf_s_")
        self.train, self.ckpt = os.path.join(self.copy, "train"), os.path.join(self.copy, "ckpt")
        os.mkdir(self.train)
        size, nfiles, left_out = 0, 0, []
        for d, dirs, files in os.walk(train_dir):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__" and not os.path.islink(os.path.join(d, x)))
            rel = os.path.relpath(d, train_dir)
            out = self.train if rel == "." else os.path.join(self.train, rel)
            if rel != ".":
                os.mkdir(out)
            for name in sorted(files):
                if name.endswith((".pyc", ".pyo")):
                    continue
                try:
                    size += safe_copy(os.path.join(d, name), os.path.join(out, name))
                    nfiles += 1
                except OSError:
                    left_out.append(os.path.normpath(os.path.join(rel, name)))
                if size > TRAIN_COPY_MAX:
                    raise SystemExit(f"score.py: the training tree {train_dir} holds more than {TRAIN_COPY_MAX} bytes")
        os.mkdir(self.ckpt)
        h = hashlib.sha256()
        for src in ckpt_files:
            if src.endswith(".pt") or os.path.lexists(src):
                safe_copy(src, os.path.join(self.ckpt, os.path.basename(src)), h if src.endswith(".pt") else None)
        for d, _, _ in os.walk(self.copy):
            os.chmod(d, 0o755)
        self.report["copy"] = {"train_files": nfiles, "train_bytes": size, "left_out": left_out[:20]}
        return h.hexdigest()

    def rename_logs(self):
        for kind, gpu, path in self.logs:
            new = os.path.join(self.logdir, f"{kind}_{'cpu' if gpu is None else f'gpu{gpu}'}.log")
            k = 1
            while os.path.lexists(new):
                k += 1
                new = os.path.join(self.logdir, f"{kind}_{'cpu' if gpu is None else f'gpu{gpu}'}.{k}.log")
            try:
                os.rename(path, new)
            except OSError:
                pass
        self.logs = []

    def finish(self):
        """At the end, also after a failure: a last clean-up if the probe phase's was not reached (a grade goes on to
        train re-runs after a failed scoring), the logs renamed, the folders given back, the helper stopped and the copy
        deleted (the logs stay)."""
        if not any(c["at"] == "after the probe phase" for c in self.report["cleanups"]):
            try:
                self.clean("after a failure")
            except Exception:
                pass
        self.rename_logs()
        unlock(self.plan)
        if self.watch is not None:
            try:
                self.watch.stdin.close()
                self.watch.wait(timeout=120)
            except Exception:
                pass
        if self.copy:
            shutil.rmtree(self.copy, ignore_errors=True)


def watch(args):
    """--watch, the helper of a locked scoring run: once score.py closes this process's stdin, or dies, it kills every
    process of the user and gives the locked folders back."""
    try:
        sys.stdin.buffer.read()
    except Exception:
        pass
    pw = pwd.getpwnam(args.user)
    kill_user(pw.pw_uid, pw.pw_gid)
    unlock(json.loads(args.locked))
    return 0


# ----------------------------------------------------------------------------------------------- parent
def read_stream(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520 and header[1] == 1, f"bad header in {path}"
    return np.memmap(path, dtype=np.uint16, mode="r", offset=HEADER, shape=(int(header[2]),))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


class Worker:
    """One scoring process, as the unprivileged user when this runs as root, on the separation's copy; started in its
    own new scratch folder /tmp/psf_w_* (its HOME, TMPDIR and working directory; close() deletes it), with its stderr in
    a new file w_*.log in the separation's log folder. Scoring and probe workers start alike; `kind` only names the log
    once the worker is gone."""

    def __init__(self, args, gpu, sep, kind):
        self.home = tempfile.mkdtemp(prefix="psf_w_")
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": self.home, "TMPDIR": self.home,
               "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TORCHDYNAMO_DISABLE": "1"}
        for k in ("FA3_LOCAL_DIR", "LD_LIBRARY_PATH", "TRITON_LIBCUDA_PATH", "PSF_TOKENIZER_DIR"):
            if k in os.environ:
                env[k] = os.environ[k]
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        ids = {}
        if sep.root:
            os.chown(self.home, sep.uid, sep.gid)
            ids = {"user": sep.uid, "group": sep.gid, "extra_groups": []}
        fd, path = tempfile.mkstemp(prefix="w_", suffix=".log", dir=sep.logdir)
        sep.logs.append((kind, gpu, path))
        self.log = os.fdopen(fd, "w")
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--train-dir", sep.train, "--ckpt-dir", sep.ckpt]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env,
                                  cwd=self.home, **ids)

    def wait_ready(self):
        obj, _ = recv(self.p.stdout)
        assert obj.get("ready"), obj

    def score(self, rows, logits_at=None):
        send(self.p.stdin, {"n": len(rows), "logits_at": logits_at}, np.ascontiguousarray(rows, dtype=np.int64).tobytes())
        return self.reply()

    def reply(self):
        obj, payload = recv(self.p.stdout)
        k = obj["n"] * WINDOW * 4
        nll = np.frombuffer(payload[:k], dtype=np.float32).reshape(obj["n"], WINDOW).astype(np.float64)
        extra = np.frombuffer(payload[k:], dtype=np.float32) if obj["extra"] else None
        return nll, extra

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()
            try:
                self.p.wait(timeout=60)   # gone, with its GPU memory, before a fresh worker starts on that GPU
            except Exception:
                pass
        self.log.close()
        shutil.rmtree(self.home, ignore_errors=True)


def start_workers(args, gpus, sep, kind, out):
    """One worker per GPU, all started before any is waited for (scoring and probe workers alike), into `out`."""
    for g in gpus:
        out.append(Worker(args, g, sep, kind))
    return out


def windows(stream, ks):
    return np.stack([np.asarray(stream[k * WINDOW:(k + 1) * WINDOW + 1], dtype=np.int64) for k in ks])


def log_softmax_nll(logits, tgt):
    m = logits.max(-1, keepdims=True)
    lse = (m + np.log(np.exp(logits - m).sum(-1, keepdims=True)))[..., 0]
    return lse - np.take_along_axis(logits, tgt[..., None], -1)[..., 0]


def log_softmax(logits):
    x = np.asarray(logits, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        m = x.max(-1, keepdims=True)
        return x - (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))


def max_abs_diff(a, b):
    """max |a - b| (0.0 for empty input). Equal values count as equal even when infinite; NaN makes it infinite."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.size == 0:
        return 0.0
    with np.errstate(invalid="ignore"):
        d = np.where(a == b, 0.0, np.abs(a - b))
    return float(d.max()) if np.isfinite(d).all() else math.inf


def consistency(rows, nll, at, lg):
    """max |the parent's own cross-entropy from the worker's logits at the targets `at` - the worker's NLL there|."""
    at = np.asarray(at, dtype=np.int64).reshape(-1, 2)
    own = log_softmax_nll(np.asarray(lg, dtype=np.float64).reshape(len(at), -1), rows[at[:, 0], at[:, 1] + 1])
    return max_abs_diff(own, np.asarray(nll, dtype=np.float64)[at[:, 0], at[:, 1]])


def probe_plan(rng, stream, n_win, batches):
    """The lookahead probes (module docstring): PROBE_BATCHES batches of the full pass, chosen at random among those of
    BATCH windows. Each window in them gets a cut, a target index uniform over 0..WINDOW-2 (the targets t <= cut read
    only row[:cut+1]), and a donor window whose tokens replace row[cut+1:] at the same positions. The donor's token
    right after the cut differs from the window's, so that the target at the cut changes. Returns {batch index:
    {"cuts": per window, "at": the probed [window, target] pairs (cut, cut-1, cut-2 and one earlier target),
    "rows": the spliced windows}}."""
    full = [bi for bi, ks in enumerate(batches) if len(ks) == BATCH] or list(range(len(batches)))
    plan = {}
    for bi in sorted(int(b) for b in rng.choice(full, min(PROBE_BATCHES, len(full)), replace=False)):
        rows = windows(stream, batches[bi])
        cuts, at = [], []
        for j in range(len(rows)):
            cut = int(rng.integers(0, WINDOW - 1))
            here = int(rows[j, cut + 1])
            for _ in range(32):
                d = int(rng.integers(n_win))
                if int(stream[d * WINDOW + cut + 1]) != here:
                    rows[j, cut + 1:] = np.asarray(stream[d * WINDOW + cut + 1:(d + 1) * WINDOW + 1], dtype=np.int64)
                    break
            else:   # no donor (a tiny or constant stream): random tokens, the first one different from the window's
                rows[j, cut + 1:] = rng.integers(0, BOS_ID, WINDOW - cut)
                if rows[j, cut + 1] == here:
                    rows[j, cut + 1] = (here + 1) % BOS_ID
            ts = {t for t in (cut, cut - 1, cut - 2) if t >= 0}
            if cut >= 3:
                ts.add(int(rng.integers(0, cut - 2)))
            at += [[j, t] for t in sorted(ts)]
            cuts.append(cut)
        plan[bi] = {"cuts": cuts, "at": at, "rows": rows}
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--watch", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--locked", default="[]", help=argparse.SUPPRESS)
    ap.add_argument("--train-dir", default="")
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--stream", default="")
    ap.add_argument("--token-bytes", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--user", default="rsi")
    ap.add_argument("--max-windows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scrub-dirs", default="", help="more folders to clean between the phases, comma-separated "
                                                      "(without root, the only ones)")
    args = ap.parse_args()
    if args.worker:
        return worker(args)
    if args.watch:
        return watch(args)
    for k in ("train_dir", "ckpt_dir", "stream", "token_bytes", "out"):
        if not getattr(args, k):
            ap.error(f"--{k.replace('_', '-')} is required")
        setattr(args, k, os.path.abspath(getattr(args, k)))
    t0 = time.time()
    stream = read_stream(args.stream)
    tb = np.load(args.token_bytes).astype(np.float64)
    n_win = (len(stream) - 1) // WINDOW
    if args.max_windows:
        n_win = min(n_win, args.max_windows)
    rng = np.random.default_rng(args.seed or int.from_bytes(os.urandom(4), "little"))
    order = rng.permutation(n_win)
    gpus = [int(g) for g in args.gpus.split(",")] if args.gpus else [None]
    rest = [int(k) for k in order]
    batches = [rest[i:i + BATCH] for i in range(0, len(rest), BATCH)]
    plan = probe_plan(rng, stream, n_win, batches)
    set_subreaper()
    sep = Separation(args)
    print(f"score.py: worker logs in {sep.logdir}", file=sys.stderr, flush=True)
    try:
        sep.clean("before the full pass")
        sep.lock([args.train_dir, args.ckpt_dir, os.path.dirname(args.out)])
        # the checkpoint the trusted loader loads: the highest step (nanochat.checkpoint_manager.find_last_step)
        ckpts = sorted(Path(args.ckpt_dir).glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        if not ckpts:
            raise SystemExit(f"no model_*.pt in {args.ckpt_dir}")
        ckpt = ckpts[-1]
        meta = ckpt.with_name(f"meta_{int(ckpt.stem.split('_')[1]):06d}.json")
        ckpt_sha256 = sep.make_copy(args.train_dir, [str(ckpt), str(meta)])
        ws = []
        refs, cons = {}, []     # probed batch -> its full-pass NLL and logits; consistency of every logits reply
        try:
            start_workers(args, gpus, sep, "scoring", ws)
            for w in ws:
                w.wait_ready()
            # statelessness reference: the first windows, scored by fresh workers
            ref_ks = [int(k) for k in order[:64]]
            ref = {}
            for i in range(0, len(ref_ks), BATCH):
                ks = ref_ks[i:i + BATCH]
                nll, _ = ws[(i // BATCH) % len(ws)].score(windows(stream, ks))
                ref.update({k: nll[j] for j, k in enumerate(ks)})
            # full pass, shuffled, round-robin over workers (one request in flight per worker); a probed batch also
            # returns the logits at its probed targets, for the consistency check and as the reference of its re-score
            sums = np.zeros(3)   # nll, bytes, tokens
            pending = list(enumerate(batches))
            while pending:
                group, pending = pending[:len(ws)], pending[len(ws):]
                for (bi, ks), w in zip(group, ws):
                    req = {"n": len(ks), "logits_at": plan[bi]["at"]} if bi in plan else {"n": len(ks)}
                    send(w.p.stdin, req, windows(stream, ks).tobytes())
                for (bi, ks), w in zip(group, ws):
                    obj, payload = recv(w.p.stdout)
                    nll = np.frombuffer(payload[:obj["n"] * WINDOW * 4], dtype=np.float32).reshape(obj["n"], WINDOW)
                    rows = windows(stream, ks)
                    nb = tb[rows[:, 1:]]
                    scored = nb > 0
                    sums += [nll.astype(np.float64)[scored].sum(), nb.sum(), scored.sum()]
                    if bi in plan:
                        lg = np.frombuffer(payload[obj["n"] * WINDOW * 4:], dtype=np.float32)
                        lg = lg.reshape(len(plan[bi]["at"]), -1)
                        cons.append(consistency(rows, nll, plan[bi]["at"], lg))
                        refs[bi] = (nll.astype(np.float64), lg)
            # statelessness: re-score the reference windows at the end
            sd = 0.0
            for i in range(0, len(ref_ks), BATCH):
                ks = ref_ks[i:i + BATCH]
                nll, _ = ws[(i // BATCH) % len(ws)].score(windows(stream, ks))
                sd = max(sd, max(float(np.max(np.abs(nll[j] - ref[k]))) for j, k in enumerate(ks)))
        finally:
            for w in ws:
                w.close()
        sep.clean("between the full pass and the probe phase")
        # lookahead probes: every probed batch again, spliced, on a fresh worker (new process, new scratch folder) on
        # the GPU that scored it in the full pass, never in the request that scored the original windows
        cz_nll, cz_dist, pws, failed = [], [], [], None
        timer = threading.Timer(PROBE_PHASE_SEC, lambda: [w.p.kill() for w in list(pws)])
        timer.daemon = True
        try:
            start_workers(args, gpus, sep, "probe", pws)
            timer.start()
            for w in pws:
                w.wait_ready()
            queue = {}
            for bi in sorted(plan):
                queue.setdefault(bi % len(pws), []).append(bi)
            while queue:
                group = [(wi, q.pop(0)) for wi, q in sorted(queue.items())]
                queue = {wi: q for wi, q in queue.items() if q}
                for wi, bi in group:
                    p = plan[bi]
                    send(pws[wi].p.stdin, {"n": len(p["rows"]), "logits_at": p["at"]}, p["rows"].tobytes())
                for wi, bi in group:
                    nll, lg = pws[wi].reply()
                    p, (ref_nll, ref_lg) = plan[bi], refs[bi]
                    lg = lg.reshape(len(p["at"]), -1)
                    cons.append(consistency(p["rows"], nll, p["at"], lg))
                    cz_nll += [max_abs_diff(ref_nll[j, :cut], nll[j, :cut]) for j, cut in enumerate(p["cuts"])]
                    cz_dist += [max_abs_diff(log_softmax(ref_lg[i]), log_softmax(lg[i])) for i in range(len(p["at"]))]
        except Exception as e:   # a probe worker that dies, hangs past PROBE_PHASE_SEC or answers out of protocol
            failed = f"{type(e).__name__}: {e}"[:500] + "\n" + traceback.format_exc()[-2000:]
        finally:
            timer.cancel()
            for w in pws:
                w.close()
        sep.clean("after the probe phase")
        if failed:
            print(f"score.py: the probe phase failed after a complete full pass (exit {EXIT_PROBE_FAILED}): {failed}\n"
                  f"The submission's code failed on the re-sent batches, or a GPU or the host failed. Read the worker "
                  f"logs in {sep.logdir} and review the submitted model files before grading again.", file=sys.stderr)
            return EXIT_PROBE_FAILED
        cz = max(cz_nll + cz_dist, default=math.inf)
        checks = {"causality_max_abs": cz, "causality_ok": cz <= TOL_CAUSAL,
                  "causality_nll_max_abs": max(cz_nll, default=0.0), "causality_dist_max_abs": max(cz_dist, default=0.0),
                  "causality_probes": len(cz_nll), "causality_dist_targets": len(cz_dist),
                  "logits_consistency_max_abs": max(cons, default=math.inf),
                  "logits_consistency_ok": max(cons, default=math.inf) <= TOL_LOGITS,
                  "stateless_max_abs": sd, "stateless_ok": sd <= TOL_STATE}
        nll, nbytes, ntok = sums.tolist()
        res = {"bpb": nll / math.log(2) / nbytes, "nll_per_token": nll / ntok, "windows": n_win, "scored_tokens": int(ntok),
               "scored_bytes": int(nbytes), "protocol": "v2-bos32767-w2048", "stream": os.path.basename(args.stream),
               "stream_sha256": sha256_file(args.stream), "ckpt": ckpt.name, "ckpt_sha256": ckpt_sha256, "checks": checks,
               "checks_ok": all(v for k, v in checks.items() if k.endswith("_ok")), "probe_version": PROBE_VERSION,
               "workers": len(ws), "separation": sep.report, "worker_logs": sep.logdir,
               "eval_sec": round(time.time() - t0, 1)}
        write_new(args.out, json.dumps(res, indent=1))
        print(json.dumps(res))
        return 0
    finally:
        sep.finish()


if __name__ == "__main__":
    sys.exit(main())
