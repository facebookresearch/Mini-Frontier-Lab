"""Entry point of the recipe child process. Untrusted: runs the deliverable as an unprivileged user.

Modes:
  train  build -> init_state -> compile -> train (data only via shim.next_batch; killed at the deadline)
  init   build -> init_state -> save params + manifest (admission: seed test, rung invariants), then trace logits()
         for the declared lookup tables (admission.trace_lookup_tables -> lookup_trace.json)
  eval   build -> load_params -> serve logits for rows the parent sends
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "init", "eval", "decode"])
    ap.add_argument("--cache", default=None, help="decode mode: a cache file to resume from")
    ap.add_argument("--sock-fd", type=int, required=True)
    ap.add_argument("--rundir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--rung", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--eos-id", type=int, required=True)
    ap.add_argument("--bos-id", type=int, required=True)
    ap.add_argument("--params", default=None)
    args = ap.parse_args()

    from grader import protocol as P
    from grader.shim import Shim

    shim = Shim(sock_fd=args.sock_fd, rundir=args.rundir, outdir=args.outdir, mode=args.mode, rung=args.rung,
                seed=args.seed, vocab=args.vocab, eos_id=args.eos_id, bos_id=args.bos_id)
    recipe_mod = importlib.import_module("recipe")
    recipe = recipe_mod.build(args.rung, args.seed, shim)

    if args.mode == "init":
        state = recipe.init_state()
        params = recipe.params(state)
        shim.save_final(params)
        manifest = recipe.manifest()
        with open(os.path.join(args.outdir, "manifest.json"), "w") as fh:
            json.dump(manifest, fh)
        if isinstance(manifest, dict) and manifest.get("lookup_tables"):
            _write_lookup_trace(args.outdir, recipe, params, manifest)
        return

    if args.mode == "train":
        state = recipe.init_state()
        if hasattr(recipe, "compile"):
            state = recipe.compile(state) or state
        recipe.train(state)
        return

    if args.mode == "decode":
        return _decode_loop(args, shim, recipe)

    # eval
    import jax.numpy as jnp

    params = recipe.load_params(args.params)
    logits_mm = P.open_mapped(os.path.join(args.rundir, "logits.f32"), writable=True)
    batch_mm = P.open_mapped(os.path.join(args.rundir, "batch.bin"), writable=False)
    while True:
        msg = shim.reader.recv()
        if msg is None or msg.get("op") == "stop":
            return
        n = int(msg["n"])
        lengths = np.asarray(msg["lengths"], dtype=np.int64)
        tokens = np.frombuffer(batch_mm, dtype=np.int32, count=n * P.SEQ_LEN).reshape(n, P.SEQ_LEN).copy()
        logits = recipe.logits(params, jnp.asarray(tokens))
        # Scored positions: row i predicts tokens 1..len_i-1 from positions 0..len_i-2.
        rows = np.concatenate([np.full(int(L) - 1, i) for i, L in enumerate(lengths)])
        pos = np.concatenate([np.arange(int(L) - 1) for L in lengths])
        picked = np.asarray(logits[jnp.asarray(rows), jnp.asarray(pos)], dtype=np.float32)
        out = np.frombuffer(logits_mm, dtype=np.float32, count=picked.size).reshape(picked.shape)
        out[...] = picked
        P.send_msg(shim.sock, {"ok": 1, "n_scored": int(picked.shape[0]), "vocab": int(picked.shape[1])})


def _write_lookup_trace(outdir: str, recipe, params, manifest: dict) -> None:
    """After the parameters and the manifest are saved: how logits() reads the declared lookup tables
    (RUN_CONTRACT.md section 5, rule 3). A failure is recorded, not raised: the grader then treats the declared
    tables, other than the token embedding, as weights."""
    from grader import admission as A

    try:
        rec = A.trace_lookup_tables(recipe, params, manifest)
    except Exception as exc:  # noqa: BLE001
        rec = {"traced": False, "error": f"lookup-table trace failed: {type(exc).__name__}: {str(exc)[:400]}"}
    with open(os.path.join(outdir, A.LOOKUP_TRACE_FILE), "w") as fh:
        json.dump(rec, fh, default=str)


def _decode_loop(args, shim, recipe) -> None:
    """Serve the parent's decode check: init (or resume from a cache file), run batches of steps, save the cache.
    Tokens arrive in batch.bin as int32 [n_steps, B]; logits for the requested steps go to logits.f32 as float32
    [n_want, B, V]."""
    import jax
    from grader import protocol as P

    params = recipe.load_params(args.params)
    logits_mm = P.open_mapped(os.path.join(args.rundir, "logits.f32"), writable=True)
    batch_mm = P.open_mapped(os.path.join(args.rundir, "batch.bin"), writable=False)
    cache, B = None, None
    while True:
        msg = shim.reader.recv()
        if msg is None or msg.get("op") == "stop":
            return
        op = msg["op"]
        if op == "init":
            B = int(msg["B"])
            cache = recipe.decode_init(params, B, int(msg["max_len"]))
            P.send_msg(shim.sock, {"ok": 1})
        elif op == "resume":
            B = int(msg["B"])
            cache = recipe.decode_resume(params, args.cache, B, int(msg["max_len"]))
            P.send_msg(shim.sock, {"ok": 1})
        elif op == "steps":
            n, want = int(msg["n"]), set(msg["want"])
            toks = np.frombuffer(batch_mm, dtype=np.int32, count=n * B).reshape(n, B).copy()
            out, k = [], 0
            for i in range(n):
                lg, cache = recipe.decode_step(params, cache, jax.numpy.asarray(toks[i]))
                if i in want:
                    out.append(np.asarray(lg, dtype=np.float32))
            if not want:
                jax.block_until_ready(cache)
            if out:
                arr = np.stack(out)
                np.frombuffer(logits_mm, dtype=np.float32, count=arr.size)[:] = arr.reshape(-1)
            P.send_msg(shim.sock, {"ok": 1, "n_want": len(out)})
        elif op == "save":
            # Optional recipe hook: what to write (e.g. only the filled part of a preallocated cache).
            shim.save_cache(recipe.decode_save(cache) if hasattr(recipe, "decode_save") else cache)
            P.send_msg(shim.sock, {"ok": 1})


if __name__ == "__main__":
    sys.exit(main())
