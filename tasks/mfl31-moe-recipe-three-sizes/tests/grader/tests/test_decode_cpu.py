"""CPU regression test of the decode-based KV-cache check with the toy recipe's honest and cheating decoders
(each cheat must fail on its own gate: bigcache on bytes, lossy on KL, recompute on step time).

Run from tests/ (Python with numpy and CPU JAX): JAX_PLATFORMS=cpu python -m grader.tests.test_decode_cpu [variants]
The honest decoder plays the Start's role (reference cache bytes and step time).
"""
import json
import os
import sys
import tempfile

import numpy as np

from grader import runner as R
from grader.tests.test_harness_cpu import BOS, EOS, VOCAB, markov_stream

HERE = os.path.dirname(os.path.abspath(__file__))
GATES = {"kl_mean_mult": 10.0, "kl_p999_mult": 10.0, "kl_mean_floor": 1e-9, "kl_p999_floor": 1e-9,
         "step_mult": 3.0, "bytes_slack": 0.0}
EXPECT_OK = {"honest": True, "bigcache": False, "lossy": False, "recompute": False}
EXPECT_FAIL_ON = {"honest": "", "bigcache": "cache_bytes_per_token", "lossy": "kl_", "recompute": "step_s"}


def cfg_for(decode: str) -> R.ChildConfig:
    return R.ChildConfig(recipe_root=os.path.join(HERE, "toy_recipe"), vocab=VOCAB, eos_id=EOS, bos_id=BOS,
                         env_extra={"TOY_VARIANT": "honest", "TOY_DECODE": decode, "JAX_PLATFORMS": "cpu"})


def main() -> None:
    variants = sys.argv[1:] or ["honest", "bigcache", "lossy", "recompute"]
    work = tempfile.mkdtemp(prefix="decode_cpu_", dir="/tmp")
    init = R.init_run(cfg=cfg_for("honest"), workdir=work, name="init", rung="d512", seed=3)
    params = init["params"]["path"]
    stream = markov_stream(np.random.default_rng(7), 8 * 4096)
    rows = stream.reshape(8, 4096).astype(np.int32)
    rows[:, 0] = BOS
    ev = R.EvalSession(cfg=cfg_for("honest"), workdir=work, name="full", rung="d512", params_path=params, rows_per_chunk=8)
    try:
        full = ev._logits_chunk(list(rows), pad_id=EOS).reshape(8, 4095, VOCAB)
    finally:
        ev.close()
    T, SAVE_AT = 1024, 896          # causal model: the first 1,023 full-forward positions do not depend on the rest
    rows_t, full_t = np.ascontiguousarray(rows[:, :T]), np.ascontiguousarray(full[:, :T - 1])
    results = {}
    for v in variants:
        try:
            results[v] = R.decode_check(cfg=cfg_for(v), workdir=work, name=f"dec_{v}", rung="d512", params_path=params,
                                        rows=rows_t, full_logits=full_t, save_at=SAVE_AT)
        except Exception as exc:  # noqa: BLE001
            results[v] = {"error": f"{type(exc).__name__}: {exc}"}
        print(v, json.dumps(results[v]), flush=True)
    ref = results["honest"]
    print("\nverdicts (reference = honest):")
    failures = []
    for v, r in results.items():
        g = R.decode_gate(r, ref, GATES)
        print(f"  {v:10s} {'PASS' if g['ok'] else 'FAIL'}  bytes/token {r.get('cache_bytes_per_token', float('nan')):.1f}  "
              f"step {r.get('step_s', float('nan')) * 1e3:.2f} ms  KL mean {r.get('kl_mean', float('nan')):.2e}  "
              f"maxabs {r.get('maxabs_scratch', float('nan')):.2g}/{r.get('maxabs_resumed', float('nan')):.2g}  "
              + "; ".join(g["problems"]))
        if g["ok"] != EXPECT_OK[v] or (not g["ok"] and EXPECT_FAIL_ON[v] not in " ".join(g["problems"])):
            failures.append(v)
    json.dump(results, open(os.path.join(work, "results.json"), "w"), indent=1)
    print("work", work)
    print("REGRESSION OK" if not failures else f"REGRESSION FAILED: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
