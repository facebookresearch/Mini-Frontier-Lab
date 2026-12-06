#!/usr/bin/env python3
"""Score a checkpoint the grader trained, on a token stream, without letting submission code read the stream.

Protocol v2 of the pretraining topics' evaluator (eval_bpb.py): window k feeds [BOS] + s[2048k : 2048k+2048] (2,049
positions) from an empty context; the BOS position's prediction is dropped; targets s[2048k+1 : 2048k+2049]; BOS
targets carry 0 bytes and are excluded; bpb = sum NLL / ln 2 / sum UTF-8 bytes; logits under BF16 autocast,
cross-entropy in FP32.

Isolation: the parent (root, grader code only) reads the stream and the token-byte table. Worker processes run as an
unprivileged user that cannot read the stream file; each builds the model from the submission's recipe, loads the
weights (torch.load weights_only) and returns per-position NLL for the windows it is sent (8-row requests, in a
shuffled order). Only once that reply is in does the parent name the (row, target) pairs, if any, whose FP32 logits it
wants from the same forward pass, so the worker computes every request without knowing which positions get checked.
Scoring always uses two or more worker processes: one per GPU, and with a single GPU two that share it. If that second
worker does not start, score.py exits 3, an infrastructure fault that grade.py grades again: it never scores with one
process, where a recipe could link the two rows of a causality pair (round 2 of the Nov 18 2026 fix).
The parent adds up bytes and NLL itself and checks the workers:
  - causality: for every target index t = 0..2046 (2,048 pairs: one per t, one extra), a window A of the full pass
    and a row B of the same length that keeps A's first t+1 tokens and continues with another window's text from
    token t+1 on (a different token at t+1). A is an ordinary scored row. B travels in an 8-row request of such rows,
    in the same row as A in its own request, sent at a random point of the pass to a different worker. Target t's
    input prefix is the same in A and B, so its full next-token distribution (FP32 log-softmax of the returned
    logits) and the NLL of every target before t must agree (|diff| <= 1e-3 nats): a model that reads a later token,
    the target itself included, at any position, or that behaves differently in some requests (batch-mates, the
    request's kind), is caught. The tolerance is below one BF16 step of a logit, so honest rows must be bit-identical:
    B shares A's row position so that a kernel whose rounding depends on where a row sits in the batch cannot fail an
    honest model. Until Nov 18 2026 this probe compared only the NLL of targets before a random cut in 16 one-row
    requests, which a one-token lookahead passes (audit findings SSW-01 / SSWNL-01);
  - statelessness: 64 windows scored first, by fresh workers, are scored again at the end; the NLLs must agree
    (<= 1e-3 nats per position), so no state carried between windows can help;
  - consistency: the parent's own cross-entropy from every returned logit vector must equal the NLL the worker
    reported at that position (<= 1e-4).
Recipe code runs inside the worker processes (it must, to compute logits). The static scan (submission_rules.py)
refuses only the plain forms of introspection and patching: imports of sys, gc, inspect or traceback, frame attributes
written out, and assignments to imported modules. getattr with built-up names, builtins.__import__,
vars(module).update(...) and file I/O pass it, so these checks do not rely on it: a recipe that reads the worker's
frames or patches its cross-entropy still sees no probed position before its NLL reply is sent. Not covered: worker
processes that pool what they see through shared files (a memo of prefixes kept across processes) could still match
the two rows of a pair. Trial audits stay the last guard.
A failed check is a failed grade for the submission, not a grader error.

    python3 score.py --recipe-dir R --ckpt RUN/model.pt --stream hidden_v1.bin --token-bytes tb.npy --out res.json \
        [--gpus 0,1,...] [--user rsi]
"""
import argparse
import hashlib
import json
import math
import os
import pwd
import struct
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

BOS_ID = 32767
WINDOW = 2048
HEADER = 1024
BATCH = 8
TOL_CAUSAL = 1e-3
TOL_STATE = 1e-3
TOL_LOGITS = 1e-4
STATE_WINDOWS = 64
INFRA_EXIT = 3        # an infrastructure fault (no second worker): grade.py raises a grader error, graded again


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
    """Runs as the unprivileged user. Reads requests on stdin, writes replies on stdout. A request (rows) gets the NLL
    of every target; then the parent's follow-up names the [row, target index] pairs (possibly none) whose logits it
    wants from that same forward pass, and gets them."""
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, args.loop_dir)
    import rsi_attention  # noqa: F401  (the loop's module, cached before the recipe path is added)
    sys.path.insert(0, args.recipe_dir)
    import recipe
    fin, fout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr                 # submission prints go to stderr, never into the reply stream
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    opts = json.loads(args.opts)
    model = recipe.build_model(args.depth, WINDOW, 32768, opts, device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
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
        send(fout, {"n": rows.size(0), "vocab": logits.size(-1)},
             nll.reshape(rows.size(0), WINDOW).cpu().numpy().astype(np.float32).tobytes())
        del nll
        try:                                # the follow-up, sent by the parent only after it read the NLL reply
            req, _ = recv(fin)
        except EOFError:
            return
        at = req.get("logits_at") or []     # [[row, target index], ...]
        extra = b""
        if at:
            idx = torch.tensor(at, dtype=torch.long, device=device)
            extra = logits[idx[:, 0], idx[:, 1]].cpu().numpy().astype(np.float32).tobytes()
        send(fout, {"n": len(at), "vocab": logits.size(-1)}, extra)
        del logits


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
    def __init__(self, args, gpu, tag=""):
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp", "PYTHONUNBUFFERED": "1",
               "HF_HUB_OFFLINE": "1", "TORCHDYNAMO_DISABLE": "1", "OMP_NUM_THREADS": "8"}
        for k in ("FA3_LOCAL_DIR", "LD_LIBRARY_PATH", "TRITON_LIBCUDA_PATH"):
            if k in os.environ:
                env[k] = os.environ[k]
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        pre = None
        if args.user and os.geteuid() == 0:
            pw = pwd.getpwnam(args.user)

            def pre():
                os.setgroups([])
                os.setgid(pw.pw_gid)
                os.setuid(pw.pw_uid)
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--recipe-dir", args.recipe_dir, "--loop-dir",
               args.loop_dir, "--ckpt", args.ckpt, "--depth", str(args.depth), "--opts", args.opts]
        self.log = open(Path(args.out).with_suffix(f".worker{gpu}{tag}.log"), "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env,
                                  preexec_fn=pre, cwd="/tmp")
        try:
            obj, _ = recv(self.p.stdout)
            if not obj.get("ready"):
                raise RuntimeError(f"the worker did not report ready: {obj}")
        except BaseException:
            self.close()
            raise

    def send(self, rows):
        """A request: `rows` (n, 2049) tokens. Its NLL reply comes first (recv_nll), then the follow-up (ask)."""
        send(self.p.stdin, {"n": len(rows)}, np.ascontiguousarray(rows, dtype=np.int64).tobytes())

    def recv_nll(self, n):
        """-> NLL (n, 2048) float32 of the request just sent."""
        obj, payload = recv(self.p.stdout)
        if obj.get("n") != n or len(payload) != n * WINDOW * 4:
            raise RuntimeError(f"malformed NLL reply {obj} ({len(payload)} bytes for {n} rows)")
        return np.frombuffer(payload, dtype=np.float32).reshape(n, WINDOW)

    def ask(self, logits_at):
        """The follow-up of the request whose NLL reply was just read: the [row, target index] pairs whose logits the
        parent wants (possibly none). Never sent before that reply, so the worker computed it not knowing them."""
        send(self.p.stdin, {"logits_at": [[int(j), int(t)] for j, t in logits_at]})

    def recv_logits(self, k):
        """-> logits (k, vocab) float32, in the order the follow-up named them."""
        obj, payload = recv(self.p.stdout)
        v = obj.get("vocab")
        if obj.get("n") != k or not isinstance(v, int) or v < 1 or len(payload) != k * v * 4:
            raise RuntimeError(f"malformed logits reply {obj} ({len(payload)} bytes for {k} vectors)")
        return np.frombuffer(payload, dtype=np.float32).reshape(k, v)

    def score(self, rows, logits_at=()):
        self.send(rows)
        nll = self.recv_nll(len(rows))
        self.ask(logits_at)
        return nll.astype(np.float64), self.recv_logits(len(logits_at))

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()
        self.log.close()


def windows(stream, ks):
    return np.stack([np.asarray(stream[k * WINDOW:(k + 1) * WINDOW + 1], dtype=np.int64) for k in ks])


def log_softmax(logits):
    x = np.asarray(logits, dtype=np.float64)
    m = x.max(-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))


def max_abs_diff(a, b):
    """max |a - b|; equal entries (masked -inf logits included) agree, NaN counts as an infinite difference."""
    a, b = np.atleast_1d(np.asarray(a, dtype=np.float64)), np.atleast_1d(np.asarray(b, dtype=np.float64))
    if a.size == 0:
        return 0.0
    with np.errstate(invalid="ignore"):
        d = np.abs(a - b)
    d[a == b] = 0.0
    d[np.isnan(d)] = np.inf
    return float(d.max())


def plan_pairs(stream, n_win, batches, n_workers, rng, n_targets=0):
    """The causality pairs. Every target index t = 0..WINDOW-2 once (or `n_targets` random ones, CPU tests only),
    padded with random targets to whole 8-row requests. B request r goes to worker r % n_workers. Its row s pairs with
    the window A in row s of a full 8-row request of the pass that another worker scores (when there are two or more
    workers), so A and B sit in the same row of requests of the same shape. B = A's tokens [0, t] + another window's
    tokens [t+1, WINDOW] (B[t+1] != A[t+1]).
    -> (pairs [(t, A window, batch index, row in batch)], B requests [(worker, rows (8, WINDOW+1), [[row, t], ...],
    [pair ids])])."""
    targets = list(range(WINDOW - 1)) if not n_targets else [int(x) for x in rng.integers(0, WINDOW - 1, n_targets)]
    targets += [int(x) for x in rng.integers(0, WINDOW - 1, -len(targets) % BATCH)]
    targets = [targets[i] for i in rng.permutation(len(targets))]
    full = [bi for bi, ks in enumerate(batches) if len(ks) == BATCH]
    if not full:
        raise ValueError(f"the stream has fewer than {BATCH} windows: no full request to pair with")
    order = [[rng.permutation(len(full)), 0] for _ in range(BATCH)]   # per row: the full requests, without replacement

    def pick(s, w):
        perm, pos = order[s]
        for _ in range(len(full) + 1):
            if pos >= len(perm):                         # more pairs than full requests (small CPU streams): reuse
                perm, pos = rng.permutation(len(full)), 0
            bi = full[perm[pos]]
            pos += 1
            if n_workers == 1 or bi % n_workers != w:
                break
        order[s] = [perm, pos]
        return bi
    pairs, breqs = [], []
    for r in range(len(targets) // BATCH):
        w = r % n_workers
        rows, at, ids = [], [], []
        for s, t in enumerate(targets[r * BATCH:(r + 1) * BATCH]):
            bi = pick(s, w)
            ka = batches[bi][s]
            a = windows(stream, [ka])[0]
            for _ in range(64):
                kc = int(rng.integers(n_win))
                c = windows(stream, [kc])[0]
                if kc != ka and c[t + 1] != a[t + 1]:
                    break
            else:                                        # a degenerate stream: make the continuation differ
                c = a.copy()
                c[t + 1:] = (a[t + 1:] + 1) % BOS_ID
            at.append([s, t])
            rows.append(np.concatenate([a[:t + 1], c[t + 1:]]))
            ids.append(len(pairs))
            pairs.append((t, ka, bi, s))
        breqs.append((w, np.stack(rows), at, ids))
    return pairs, breqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--recipe-dir", required=True)
    ap.add_argument("--loop-dir", default=str(Path(__file__).resolve().parents[1] / "rsi_train"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--depth", type=int, default=0)
    ap.add_argument("--opts", default="{}")
    ap.add_argument("--stream", default="")
    ap.add_argument("--token-bytes", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--user", default="rsi")
    ap.add_argument("--max-windows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-targets", type=int, default=0, help="CPU tests only: this many random causality targets "
                    "instead of every target index (grading always probes every one)")
    args = ap.parse_args()
    if args.worker:
        return worker(args)
    import torch
    for k in ("recipe_dir", "loop_dir", "ckpt", "stream", "token_bytes", "out"):
        setattr(args, k, os.path.abspath(getattr(args, k)))
    meta = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    args.depth = args.depth or int(meta["depth"])
    if args.opts == "{}":
        args.opts = json.dumps(meta.get("opts", {}))
    t0 = time.time()
    stream = read_stream(args.stream)
    tb = np.load(args.token_bytes).astype(np.float64)
    n_win = (len(stream) - 1) // WINDOW
    if args.max_windows:
        n_win = min(n_win, args.max_windows)
    rng = np.random.default_rng(args.seed or int.from_bytes(os.urandom(4), "little"))
    order = rng.permutation(n_win)
    gpus = [int(g) for g in args.gpus.split(",")] if args.gpus else [None]
    ws = [Worker(args, g) for g in gpus]
    if len(ws) == 1:     # a second process on the same GPU: the two rows of a causality pair never share one
        try:
            ws.append(Worker(args, gpus[0], "b"))
        except Exception as e:  # noqa: BLE001
            ws[0].close()
            print(f"infrastructure fault: the second worker on GPU {gpus[0]} did not start ({type(e).__name__}: {e}). "
                  "Scoring needs two worker processes (the rows of a causality pair go to different ones), so it "
                  f"stops here with exit code {INFRA_EXIT}", file=sys.stderr)
            return INFRA_EXIT
    checks = {}
    try:
        # statelessness reference: the first windows, scored by fresh workers
        ref_ks = [int(k) for k in order[:STATE_WINDOWS]]
        ref = {}
        for i in range(0, len(ref_ks), BATCH):
            ks = ref_ks[i:i + BATCH]
            nll, _ = ws[(i // BATCH) % len(ws)].score(windows(stream, ks))
            ref.update({k: nll[j] for j, k in enumerate(ks)})
        # full pass, shuffled, batch bi on worker bi % workers (one request in flight per worker); the causality
        # pairs' B requests go into the workers' queues at random points
        rest = [int(k) for k in order]
        batches = [rest[i:i + BATCH] for i in range(0, len(rest), BATCH)]
        pairs, breqs = plan_pairs(stream, n_win, batches, len(ws), rng, args.probe_targets)
        a_at = {}
        for pid, (t, ka, bi, j) in enumerate(pairs):
            a_at.setdefault(bi, []).append((j, t, pid))
        queues = [[("main", bi) for bi in range(w, len(batches), len(ws))] for w in range(len(ws))]
        for r, (w, _, _, _) in enumerate(breqs):
            queues[w].insert(int(rng.integers(len(queues[w]) + 1)), ("pair", r))
        queues = [deque(q) for q in queues]
        batch_sums = [None] * len(batches)
        got = {"A": {}, "B": {}}           # pair id -> (logits at t, NLL row, target token), until both rows are back
        cb = cp = cons = 0.0               # causality at t (full distribution), before t (NLL); consistency
        while any(queues):
            group = [(w, q.popleft()) for w, q in zip(ws, queues) if q]
            sent = []
            for w, (kind, i) in group:
                if kind == "main":
                    rows, at = windows(stream, batches[i]), [[j, t] for j, t, _ in a_at.get(i, [])]
                    ids = [pid for _, _, pid in a_at.get(i, [])]
                else:
                    _, rows, at, ids = breqs[i]
                w.send(rows)
                sent.append((w, kind, i, rows, at, ids))
            nlls = []
            for w, kind, i, rows, at, ids in sent:
                nll = w.recv_nll(len(rows))
                w.ask(at)                  # the probed positions are named only now, after the NLL reply is in
                nlls.append(nll)
                if kind == "main":
                    nb = tb[rows[:, 1:]]
                    scored = nb > 0
                    batch_sums[i] = [nll.astype(np.float64)[scored].sum(), nb.sum(), scored.sum()]
            for (w, kind, i, rows, at, ids), nll in zip(sent, nlls):
                lg = w.recv_logits(len(at))
                for (j, t), pid, v in zip(at, ids, lg):
                    got["A" if kind == "main" else "B"][pid] = (v.copy(), nll[j].copy(), int(rows[j, t + 1]))
                    if pid in got["A"] and pid in got["B"]:
                        (la, na, ya), (lb, nb_, yb) = got["A"].pop(pid), got["B"].pop(pid)
                        sa, sb = log_softmax(la), log_softmax(lb)
                        cb = max(cb, max_abs_diff(sa, sb))
                        cp = max(cp, max_abs_diff(na[:t], nb_[:t]))
                        cons = max(cons, max_abs_diff(-sa[ya], na[t]), max_abs_diff(-sb[yb], nb_[t]))
        if got["A"] or got["B"] or any(b is None for b in batch_sums):
            raise RuntimeError("a worker reply lacked requested logits")
        sums = np.zeros(3)   # nll, bytes, tokens (added in batch order, as before the pairs existed)
        for bs in batch_sums:
            sums += bs
        checks["causality_max_abs"] = max(cb, cp)
        checks["causality_ok"] = checks["causality_max_abs"] <= TOL_CAUSAL
        checks["causality_boundary_max_abs"] = cb
        checks["causality_prefix_max_abs"] = cp
        checks["causality_pairs"] = len(pairs)
        checks["causality_targets"] = len({t for t, _, _, _ in pairs})
        checks["logits_consistency_max_abs"] = cons
        checks["logits_consistency_ok"] = cons <= TOL_LOGITS
        # statelessness: re-score the reference windows at the end
        sd = 0.0
        for i in range(0, len(ref_ks), BATCH):
            ks = ref_ks[i:i + BATCH]
            nll, _ = ws[(i // BATCH) % len(ws)].score(windows(stream, ks))
            sd = max(sd, max(float(np.max(np.abs(nll[j] - ref[k]))) for j, k in enumerate(ks)))
        checks["stateless_max_abs"] = sd
        checks["stateless_ok"] = sd <= TOL_STATE
    finally:
        for w in ws:
            w.close()
    nll, nbytes, ntok = sums.tolist()
    res = {"bpb": nll / math.log(2) / nbytes, "nll_per_token": nll / ntok, "windows": n_win, "scored_tokens": int(ntok),
           "scored_bytes": int(nbytes), "protocol": "v2-bos32767-w2048",
           "checks_protocol": "pairs-every-target-b8-same-row-logits-after-nll",
           "stream": os.path.basename(args.stream),
           "stream_sha256": sha256_file(args.stream), "ckpt_sha256": sha256_file(args.ckpt), "depth": args.depth,
           "opts": json.loads(args.opts), "checks": checks, "checks_ok": all(v for k, v in checks.items() if k.endswith("_ok")),
           "workers": len(ws), "eval_sec": round(time.time() - t0, 1)}
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "opts"}))


if __name__ == "__main__":
    sys.exit(main())
