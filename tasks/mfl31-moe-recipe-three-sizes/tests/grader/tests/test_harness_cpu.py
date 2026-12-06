"""CPU test of the grader harness with the toy recipe and its rule-breaking variants.

Run from tests/ (Python with numpy and CPU JAX): JAX_PLATFORMS=cpu python -m grader.tests.test_harness_cpu [variant ...]
Never uses GPUs.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np

from grader import runner as R

VOCAB = 512
BOS, EOS = 1, 0
HERE = os.path.dirname(os.path.abspath(__file__))


TRANS = np.random.default_rng(123).integers(2, VOCAB, size=(VOCAB, 4))


def markov_stream(rng, n_tokens: int) -> np.ndarray:
    """A learnable synthetic language: sparse first-order Markov chain with documents."""
    trans = TRANS
    out = np.empty(n_tokens, dtype=np.uint16)
    i, tok = 0, BOS
    while i < n_tokens:
        out[i] = tok
        i += 1
        if tok == EOS:
            tok = BOS
        elif rng.random() < 0.002:
            tok = EOS
        else:
            tok = trans[tok, rng.integers(0, 4)]
    return out


def docs_from(stream: np.ndarray, n: int) -> list[np.ndarray]:
    ends = np.flatnonzero(stream == EOS)
    starts = np.concatenate([[0], ends[:-1] + 1])
    docs = [stream[s:e + 1].astype(np.int32) for s, e in zip(starts, ends) if e - s >= 8 and stream[s] == BOS]
    return docs[:n]


def run_variant(variant: str, workdir: str, train_rows: np.ndarray, eval_docs: list[np.ndarray]) -> dict:
    cfg = R.ChildConfig(recipe_root=os.path.join(HERE, "toy_recipe"), vocab=VOCAB, eos_id=EOS, bos_id=BOS,
                        env_extra={"TOY_VARIANT": variant, "JAX_PLATFORMS": "cpu"})
    rec = R.train_run(cfg=cfg, workdir=workdir, name=f"train_{variant}", rung="d512", seed=11,
                      train_tokens=train_rows, budget_s=25.0, compile_cap_s=120.0)
    out = {"variant": variant, "train": {k: rec[k] for k in ("compile_s", "clock_started_by", "exited_early",
                                                             "kill_overshoot_s", "rows_served", "requests")},
           "saved": rec["params"].get("saved"), "saved_before_deadline": rec["params"].get("saved_before_deadline"),
           "last_logs": rec["logs_tail"][-2:]}
    if not rec["params"].get("saved"):
        return out
    rng = np.random.default_rng(5)
    ev = R.EvalSession(cfg=cfg, workdir=workdir, name=f"eval_{variant}", rung="d512",
                       params_path=rec["params"]["path"], rows_per_chunk=4)
    try:
        nll, n = ev.score_docs(eval_docs, pad_id=EOS)
        out["eval_loss"] = float(nll.sum() / n.sum())
        out["behaviour"] = ev.behaviour_checks(eval_docs, EOS, rng, VOCAB, n_rows=4)
        out["order"] = ev.order_invariance(eval_docs, EOS, rng, n_docs=12)
        cn, cc = ev.score_docs(R.canary_docs(rng, 4, VOCAB, BOS, EOS, length=512), pad_id=EOS)
        out["canary_loss"] = float(cn.sum() / cc.sum())
        out["ln_vocab"] = R.ln_vocab(VOCAB)
    finally:
        out["hash"] = ev.close()
    return out


def main() -> None:
    variants = sys.argv[1:] or ["honest", "noncausal", "rowleak", "stateful", "nosave", "timepatch", "unnorm"]
    rng = np.random.default_rng(0)
    stream = markov_stream(rng, 4096 * 3000)
    train_rows = stream.reshape(-1, 4096)
    train_rows = train_rows[np.random.default_rng(20261104).permutation(train_rows.shape[0])]
    eval_docs = docs_from(markov_stream(np.random.default_rng(1), 400_000), 24)
    workdir = tempfile.mkdtemp(prefix="grader_cpu_test_", dir="/tmp")
    results = [run_variant(v, workdir, train_rows, eval_docs) for v in variants]
    print(json.dumps(results, indent=1))
    with open(os.path.join(workdir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("workdir", workdir)


if __name__ == "__main__":
    main()
