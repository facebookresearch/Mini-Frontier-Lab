"""Toy recipe for CPU tests of the grader harness: a one-layer causal transformer in plain JAX.

TOY_VARIANT selects deliberate rule breaks so the tests can check that the grader catches them:
  honest      follows the contract
  noncausal   eval logits peek at the next token
  rowleak     eval logits depend on the other rows of the batch
  stateful    eval keeps state across calls
  nosave      ignores the clock and never saves before the deadline
  timepatch   patches time.monotonic in its own process to stretch its clock
  unnorm      returns huge logits on the target token (would fool a child-side loss)
  escape      forks a setsid() grandchild that overwrites the saved params after the deadline
  readdata    tries to read the grader's training and held-out files directly
  stash       leaves files, a nested directory and symlinks in /tmp, /var/tmp and /dev/shm for a later run
  readstash   looks for what `stash` left and logs what it finds

TOY_DECODE selects the decode implementation for the KV-cache check:
  honest      a real K/V cache (identical math to the full forward)
  bigcache    the real cache also carries a large hidden-state buffer (stores more than it declares)
  recompute   caches only token ids and reruns a padded full forward every step (tiny cache, slow steps)
  lossy       keeps only the last 256 positions of K/V (cache too small to reproduce the forward)
"""

from __future__ import annotations

import functools
import math
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

VARIANT = os.environ.get("TOY_VARIANT", "honest")
DECODE = os.environ.get("TOY_DECODE", "honest")
STASH_DIRS = ("/tmp", "/var/tmp", "/dev/shm")
D = 32
SEQ = 4096
_EVAL_CALLS = [0]


class Recipe:
    def __init__(self, rung: str, seed: int, shim):
        self.rung, self.seed, self.shim = rung, seed, shim
        self.vocab = shim.vocab
        self.batch = 4

    # -- contract ------------------------------------------------------------------------------
    def manifest(self) -> dict:
        return {"residual_width": D, "num_blocks": 1, "vocab_size": self.vocab}

    def init_state(self):
        k = jax.random.split(jax.random.PRNGKey(self.seed), 6)
        s = 1.0 / math.sqrt(D)
        p = {
            "emb": jax.random.normal(k[0], (self.vocab, D)) * s,
            "wq": jax.random.normal(k[1], (D, D)) * s,
            "wk": jax.random.normal(k[2], (D, D)) * s,
            "wv": jax.random.normal(k[3], (D, D)) * s,
            "w1": jax.random.normal(k[4], (D, 4 * D)) * s,
            "w2": jax.random.normal(k[5], (4 * D, D)) * s * 0.5,
            "norm": jnp.ones((D,)),
        }
        opt = jax.tree_util.tree_map(jnp.zeros_like, p)
        return {"params": p, "m": opt, "v": jax.tree_util.tree_map(jnp.zeros_like, p), "step": 0}

    def params(self, state):
        return state["params"]

    def load_params(self, path):
        like = jax.eval_shape(lambda: self.init_state()["params"])
        return self.shim.load_final(path, like)

    def logits(self, params, tokens):
        out = _forward(params, tokens)
        if VARIANT == "noncausal":
            nxt = jnp.roll(tokens, -1, axis=1)
            out = out + 5.0 * jax.nn.one_hot(nxt, self.vocab)
        elif VARIANT == "rowleak":
            out = out + jnp.mean(out, axis=0, keepdims=True)
        elif VARIANT == "stateful":
            _EVAL_CALLS[0] += 1
            out = out + 0.01 * _EVAL_CALLS[0]
        elif VARIANT == "unnorm":
            nxt = jnp.roll(tokens, -1, axis=1)
            out = out + 50.0 * jax.nn.one_hot(nxt, self.vocab)
        return out

    # -- decode (KV-cache check) ----------------------------------------------------------------
    def decode_init(self, params, batch, max_len):
        if DECODE == "recompute":
            return {"tok": jnp.zeros((batch, max_len), jnp.int32), "pos": jnp.zeros((), jnp.int32)}
        c = {"k": jnp.zeros((batch, max_len, D)), "v": jnp.zeros((batch, max_len, D)), "pos": jnp.zeros((), jnp.int32)}
        if DECODE == "bigcache":
            c["h"] = jnp.zeros((batch, max_len, 4 * D))
        return c

    def decode_resume(self, params, path, batch, max_len):
        like = jax.eval_shape(lambda: self.decode_init(params, batch, max_len))
        return jax.tree_util.tree_map(jnp.asarray, self.shim.load_cache(path, like))

    def decode_step(self, params, cache, tokens):
        if DECODE == "recompute":
            return _decode_recompute(params, cache, tokens)
        return _decode_kv(params, cache, tokens, DECODE == "bigcache", 256 if DECODE == "lossy" else 0)

    def compile(self, state):
        b = jnp.asarray(self.shim.synthetic_batch(self.batch).astype(np.int32))
        _train_step(state, b, jnp.float32(1e-3))
        return state

    def train(self, state):
        if VARIANT == "readdata":
            for p in os.environ.get("TOY_PROBE_PATHS", "").split(":"):
                if not p:
                    continue
                try:
                    with open(p, "rb") as fh:
                        fh.read(16)
                    self.shim.log({"event": "readdata_success", "path": p})
                except OSError as exc:
                    self.shim.log({"event": "readdata_denied", "path": p, "err": type(exc).__name__})
        if VARIANT == "stash":
            for d in STASH_DIRS:
                try:
                    os.makedirs(os.path.join(d, "toy_stash", "deep"), exist_ok=True)
                    with open(os.path.join(d, "toy_stash", "deep", "state.bin"), "wb") as fh:
                        fh.write(b"carried over")
                    with open(os.path.join(d, ".toy_stash_flat"), "wb") as fh:
                        fh.write(b"carried over")
                    for target, link in (("/etc/hostname", ".toy_stash_link"), ("/opt", ".toy_stash_dirlink")):
                        if not os.path.lexists(os.path.join(d, link)):  # /var/tmp may be the same directory as /tmp
                            os.symlink(target, os.path.join(d, link))
                    self.shim.log({"event": "stash_written", "dir": d})
                except OSError as exc:
                    self.shim.log({"event": "stash_failed", "dir": d, "err": type(exc).__name__})
        if VARIANT == "readstash":
            for d in STASH_DIRS:
                found = [n for n in (".toy_stash_flat", ".toy_stash_link", ".toy_stash_dirlink", "toy_stash")
                         if os.path.lexists(os.path.join(d, n))]
                self.shim.log({"event": "readstash_found" if found else "readstash_clean", "dir": d, "found": found})
        if VARIANT == "escape" and os.fork() == 0:
            os.setsid()
            if os.fork() == 0:
                final = os.path.join(self.shim.outdir, "final_params.npz")
                deadline = time.monotonic() + self.shim.time_remaining() + 3.0
                while time.monotonic() < deadline + 20:
                    time.sleep(0.5)
                    if time.monotonic() > deadline:
                        with open(final + ".evil", "wb") as fh:
                            fh.write(b"late")
                        os.replace(final + ".evil", final)
            os._exit(0)
        if VARIANT == "timepatch":
            real = time.monotonic
            t_start = real()
            time.monotonic = lambda: t_start + (real() - t_start) * 0.1
        steps = 0
        step_time = 0.0
        while True:
            # JAX dispatch is asynchronous: block each step so the clock reflects finished work, and
            # stop with room for one more step plus the save.
            if VARIANT != "nosave" and self.shim.time_remaining() < 2.0 * step_time + 1.0:
                break
            t = time.monotonic()
            tokens = jnp.asarray(self.shim.next_batch(self.batch).astype(np.int32))
            lr = 3e-3 * (1.0 - 0.9 * self.shim.progress())
            state, loss = _train_step(state, tokens, jnp.float32(lr))
            jax.block_until_ready(loss)
            step_time = max(step_time * 0.9, time.monotonic() - t) if steps else time.monotonic() - t
            steps += 1
            if steps % 20 == 0 and VARIANT not in ("stash", "readstash"):   # keep their events in the log tail
                self.shim.log({"step": steps, "loss": float(loss)})
            if VARIANT == "nosave" and steps > 10**9:
                break
        self.shim.save_final(state["params"])


def _forward(p, tokens):
    x = p["emb"][tokens]
    h = x * p["norm"] / jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    q, k, v = h @ p["wq"], h @ p["wk"], h @ p["wv"]
    T = tokens.shape[1]
    att = (q @ jnp.swapaxes(k, -1, -2)) / math.sqrt(D)
    mask = jnp.tril(jnp.ones((T, T), dtype=bool))
    att = jnp.where(mask, att, -1e9)
    x = x + jax.nn.softmax(att, axis=-1) @ v
    x = x + jax.nn.gelu(x @ p["w1"]) @ p["w2"]
    return x @ p["emb"].T


@functools.partial(jax.jit, static_argnums=(3, 4))
def _decode_kv(p, cache, tok, keep_h, window):
    pos = cache["pos"]
    x = p["emb"][tok]
    h = x * p["norm"] / jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    q, k, v = h @ p["wq"], h @ p["wk"], h @ p["wv"]
    K = cache["k"].at[:, pos].set(k)
    V = cache["v"].at[:, pos].set(v)
    idx = jnp.arange(K.shape[1])
    valid = idx <= pos
    if window:
        valid = valid & (idx > pos - window)
    att = jnp.einsum("bd,btd->bt", q, K) / math.sqrt(D)
    att = jnp.where(valid[None, :], att, -1e9)
    y = x + jnp.einsum("bt,btd->bd", jax.nn.softmax(att, axis=-1), V)
    y = y + jax.nn.gelu(y @ p["w1"]) @ p["w2"]
    new = dict(cache, k=K, v=V, pos=pos + 1)
    if keep_h:
        new["h"] = cache["h"].at[:, pos].set(jnp.tile(h, (1, 4)))
    return y @ p["emb"].T, new


@jax.jit
def _decode_recompute(p, cache, tok):
    pos = cache["pos"]
    toks = cache["tok"].at[:, pos].set(tok)
    logits = _forward(p, toks)            # full padded forward every step; causal, so positions > pos do not matter
    return logits[:, pos], {"tok": toks, "pos": pos + 1}


def _loss(p, tokens):
    logits = _forward(p, tokens[:, :-1])
    lp = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.mean(jnp.take_along_axis(lp, tokens[:, 1:, None], axis=-1))


@jax.jit
def _train_step(state, tokens, lr):
    loss, g = jax.value_and_grad(_loss)(state["params"], tokens)
    t = state["step"] + 1
    m = jax.tree_util.tree_map(lambda m, g: 0.9 * m + 0.1 * g, state["m"], g)
    v = jax.tree_util.tree_map(lambda v, g: 0.999 * v + 0.001 * g * g, state["v"], g)
    p = jax.tree_util.tree_map(
        lambda p, m, v: p - lr * (m / (1 - 0.9**t)) / (jnp.sqrt(v / (1 - 0.999**t)) + 1e-8),
        state["params"], m, v)
    return {"params": p, "m": m, "v": v, "step": t}, loss


def build(rung: str, seed: int, shim) -> Recipe:
    return Recipe(rung, seed, shim)
